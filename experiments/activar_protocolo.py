"""Verificar historia y activar principal/sensibilidad sin editar raw ni splits previos."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import struct

from datasets.loader import CLASS_NAMES, allowed_files, read_spectrum, validate_spectrum
from datasets.splits import check_split, check_folds
from utils.provenance import new_run, save_json, file_hash


def main():
    original_path = Path("artifacts/results/splits/P003_20261013-165147/split_propuesto.json")
    original = json.loads(original_path.read_text())
    manifest_path = Path(original["manifest_path"])
    if file_hash(original_path) != "fb40d81662b2d0293868b4b834221968b4ea06c206d4ededfba6bc1a8abe4cce" or file_hash(manifest_path) != original["manifest_sha256"]:
        raise ValueError("Historial del split/manifiesto cambió")
    records = json.loads(manifest_path.read_text())
    check_split(records,original)
    check_folds(records,original)
    by_path = {r["path"]:r for r in records}
    checked = []
    for label,path in allowed_files():
        row = by_path[path.as_posix()]
        s = read_spectrum(path)
        digest = hashlib.sha256(struct.pack(f"<{len(s.signal)}d",*s.signal)).hexdigest()
        if s.sha256 != row["csv_sha256"] or digest != row["signal_sha256"] or label != row["class_index"] or validate_spectrum(s):
            raise ValueError(f"Inconsistencia de original: {path}")
        checked.append(row["sample_id"])
    if set(checked) != set(original["train_ids"]+original["test_ids"]):
        raise ValueError("Cobertura de originales incompleta")
    out = new_run("protocolo_autonomo",{"source_split":str(original_path),"source_hash":file_hash(original_path)})
    exact = defaultdict(list)
    for row in records:
        exact[row["signal_sha256"]].append(row)
    conflicts = [rows for rows in exact.values() if len({r["class_index"] for r in rows})>1]
    excluded = {r["sample_id"] for group in conflicts for r in group}
    snapshot_mismatches = []
    for hashes in sorted(Path("docs/programas").glob("*.sha256")):
        for line in hashes.read_text().splitlines():
            digest,path = line.split("  ",1)
            if file_hash(path) != digest:
                snapshot_mismatches.append(path)
    if snapshot_mismatches:
        raise ValueError(f"Snapshots alterados: {snapshot_mismatches}")
    audit_path = Path("artifacts/results/P002_20261013-165003/audit.json")
    audit = json.loads(audit_path.read_text())
    side = {sid:part for part in ("train","test") for sid in original[f"{part}_ids"]}
    for pair in audit["near_duplicate_pairs"]:
        if side[pair["a"]] != side[pair["b"]]:
            raise ValueError("Par casi duplicado repartido entre conjuntos")
    decision = {"authorization":"Usuario: continuación autónoma; CLAUDE.md sección 0",
                "scientific_approval":False,"assumptions":["Ciclos inferidos por índice; timestamps de un minuto",
                  "Separación temporal evalúa transferencia al tramo posterior de esta adquisición, no entre montajes"],
                "main":"600 registros y etiquetas intactos",
                "sensitivity":"Excluir SOLO los 16 miembros de grupos de señal idéntica con más de una etiqueta; otros miembros de los ciclos inferidos permanecen agrupados",
                "selection":"Media F1 macro de cinco folds progresivos agrupados; cuatro candidatos por representación",
                "test":"Evaluar una vez conjuntamente después de congelar CV; sensibilidad predefinida, nunca escoger mejor escenario"}
    config = json.loads(Path("configs/config.yaml").read_text())
    products = {}
    for name, cohort in (("principal",records),("sensibilidad",[r for r in records if r["sample_id"] not in excluded])):
        destination = Path("artifacts/results/splits")/f"{out.name}_{name}"
        destination.mkdir(parents=True,exist_ok=False)
        manifest = destination/"manifest.json"
        save_json(manifest,cohort)
        keep = {r["sample_id"] for r in cohort}
        split = deepcopy(original)
        split.update({"status":"activo_provisional_autonomia","cohort":name,"decision":decision,
                      "source_split":str(original_path),"source_split_sha256":file_hash(original_path),
                      "manifest_path":str(manifest),"manifest_sha256":file_hash(manifest),
                      "excluded_ids":sorted(excluded) if name=="sensibilidad" else []})
        for part in ("train","test"):
            split[f"{part}_ids"] = [sid for sid in original[f"{part}_ids"] if sid in keep]
            split[f"{part}_counts"] = dict(Counter(r["class_name"] for r in cohort if r["sample_id"] in split[f"{part}_ids"]))
        for group in split["groups"]:
            group["sample_ids"] = [sid for sid in group["sample_ids"] if sid in keep]
        split["groups"] = [g for g in split["groups"] if g["sample_ids"]]
        split["group_by_id"] = {sid:g for sid,g in split["group_by_id"].items() if sid in keep}
        for fold in split["validation_folds"]:
            for part in ("train","validation"):
                fold[f"{part}_ids"] = [sid for sid in fold[f"{part}_ids"] if sid in keep]
        check_split(cohort,split)
        check_folds(cohort,split)
        split_path = destination/"split.json"
        save_json(split_path,split)
        cfg = deepcopy(config)
        cfg["protocol"].update({"split_path":str(split_path),"split_sha256":file_hash(split_path),
                               "required_status":"activo_provisional_autonomia","cohort":name})
        cfg["resnet"].update({"checkpoint_path":"artifacts/models/pretrained/resnet50-11ad3fa6.pth",
                              "cache_dir":"data/features/resnet_cache","num_threads":2})
        config_path = Path("configs")/f"sesion02_{name}.json"
        save_json(config_path,cfg)
        save_json(out/f"config_{name}.json",cfg)
        products[name] = {"config_path":str(config_path),"config_sha256":file_hash(config_path),
                          "split_path":str(split_path),"split_sha256":file_hash(split_path),
                          "n":len(cohort),"train_counts":split["train_counts"],"test_counts":split["test_counts"],
                          "fold_sizes":[[len(f["train_ids"]),len(f["validation_ids"])] for f in split["validation_folds"]]}
        for path in destination.iterdir():
            path.chmod(0o444)
    save_json(Path("configs/config.yaml"),json.loads(Path(products["principal"]["config_path"]).read_text()))
    save_json(out/"protocols.json",{"products":products,"decision":decision,"n_raw_verified":len(checked),
                                   "n_conflicting_groups":len(conflicts),"n_conflicting_ids":len(excluded),
                                   "test_conflicting_ids":sorted(excluded & set(original["test_ids"])),"history_hash_mismatches":snapshot_mismatches})
    for name,product in products.items():
        print(name,product,flush=True)


if __name__ == "__main__":
    main()
