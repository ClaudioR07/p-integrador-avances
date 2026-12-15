"""Materializar propuesta y tablas sin entrenar ni consultar métricas de test."""
from pathlib import Path
import argparse
import csv
import json

from datasets.splits import propose_split, forward_group_folds
from utils.provenance import new_run, save_json, file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    out = new_run("protocolo", {"audit":str(args.audit),"test_fraction":.2,"folds":5})
    records = json.loads((args.audit / "manifest.json").read_text())
    audit = json.loads((args.audit / "audit.json").read_text())
    if audit["failures"] or audit["issues"]:
        raise ValueError("La auditoría tiene anomalías")
    proposal = propose_split(records, audit["near_duplicate_pairs"])
    proposal["manifest_path"] = str(args.audit / "manifest.json")
    proposal["manifest_sha256"] = file_hash(args.audit / "manifest.json")
    proposal["audit_sha256"] = file_hash(args.audit / "audit.json")
    proposal["conflicting_duplicate_groups"] = len(audit["exact_signal_duplicates"])
    proposal["validation_folds"] = forward_group_folds(proposal)
    destination = Path("artifacts/results/splits") / out.name
    destination.mkdir(parents=True, exist_ok=False)
    save_json(destination / "split_propuesto.json", proposal)
    with (destination / "assignment.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["sample_id","class_name","path","group_id","partition"])
        writer.writeheader()
        writer.writerows({"sample_id":r["sample_id"],"class_name":r["class_name"],"path":r["path"],
                          "group_id":proposal["group_by_id"][r["sample_id"]],
                          "partition":"train" if r["sample_id"] in proposal["train_ids"] else "test"} for r in records)
    save_json(out / "protocol_summary.json", {"split_path":str(destination / "split_propuesto.json"),
               "split_sha256":file_hash(destination / "split_propuesto.json"), "status":proposal["status"],
               "counts":{"train":proposal["train_counts"],"test":proposal["test_counts"]},
               "n_groups":len(proposal["groups"]),"boundary":proposal["chronological_boundary"],
               "fold_sizes":[[len(f["train_ids"]),len(f["validation_ids"])] for f in proposal["validation_folds"]]})
    print("Split PROPUESTO, pendiente de validar:", destination)
    print("Grupos:",len(proposal["groups"]), "Train:",proposal["train_counts"], "Test:",proposal["test_counts"])
    print("Frontera temporal:",proposal["chronological_boundary"])
    print("Folds:",[(len(f["train_ids"]),len(f["validation_ids"])) for f in proposal["validation_folds"]])


if __name__ == "__main__":
    main()
