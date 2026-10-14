"""Propuestas por ciclos inferidos y validación progresiva, nunca split aleatorio."""
from collections import Counter, defaultdict
import hashlib
import re

from datasets.loader import CLASS_NAMES


def propose_split(records, near_pairs=()):
    by_id = {r["sample_id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("IDs repetidos")
    parent = {sid: sid for sid in by_id}

    def find(sid):
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    def union(a, b):
        parent[find(a)] = find(b)

    indices, timestamps, hashes = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in records:
        match = re.search(r"-(\d+)\.csv$", r["path"])
        if not match or not r["date_time_raw"]:
            raise ValueError("Falta índice de ciclo o fecha: no inferir una sesión")
        indices[int(match[1])].append(r["sample_id"])
        timestamps[r["date_time_raw"]].append(r["sample_id"])
        hashes[r["signal_sha256"]].append(r["sample_id"])
    for index, ids in indices.items():
        if Counter(by_id[sid]["class_name"] for sid in ids) != Counter({name: 1 for name in CLASS_NAMES}):
            raise ValueError(f"Ciclo inferido {index} no tiene exactamente una medición por clase")
    for collection in (indices, timestamps, hashes):
        for ids in collection.values():
            for sid in ids[1:]:
                union(ids[0], sid)
    for pair in near_pairs:
        union(pair["a"], pair["b"])
    components = defaultdict(list)
    for sid in by_id:
        components[find(sid)].append(sid)
    groups = []
    for ids in components.values():
        ordered = sorted(ids)
        times = [by_id[sid]["date_time_raw"] for sid in ids]
        group = {"group_id": hashlib.sha256("\n".join(ordered).encode()).hexdigest()[:24],
                 "sample_ids": ordered, "first_raw": min(times), "last_raw": max(times),
                 "cycles": len(ids)//6}
        groups.append(group)
    groups.sort(key=lambda g: (g["first_raw"],g["group_id"]))
    n_cycles = len(indices)
    if n_cycles % 5:
        raise ValueError("80/20 exacto no compatible con número de ciclos")
    target = n_cycles//5
    # Priorizar grupos más tardíos. La DP solo usa tamaños y cronología, nunca señales/metricas.
    solutions = {0: []}
    for group in reversed(groups):
        for count, selected in list(solutions.items()):
            new_count = count+group["cycles"]
            if new_count <= target and new_count not in solutions:
                solutions[new_count] = selected+[group["group_id"]]
    if target not in solutions:
        raise ValueError("No existe 80/20 exacto sin romper componentes correlacionados")
    test_groups = set(solutions[target])
    train_ids, test_ids, group_by_id = [], [], {}
    for group in groups:
        destination = test_ids if group["group_id"] in test_groups else train_ids
        destination.extend(group["sample_ids"])
        group_by_id.update({sid:group["group_id"] for sid in group["sample_ids"]})
    result = {"status": "propuesta_pendiente_validacion", "seed": 20261013,
              "method": "ciclos_por_indice_unidos_por_timestamp_y_duplicados; selección temporal determinista de 20 ciclos",
              "train_ids": sorted(train_ids), "test_ids": sorted(test_ids), "groups": groups,
              "group_by_id": group_by_id, "class_order": CLASS_NAMES,
              "limitations": ["Índice compartido no demuestra ciclo físico; validar con asesor.",
                              "Una fecha/montaje posible; no demuestra generalización entre sesiones.",
                              "Etiquetas contradictorias sin corregir; propuesta no habilita entrenamiento."]}
    for part, ids in (("train",train_ids),("test",test_ids)):
        result[f"{part}_counts"] = dict(Counter(by_id[sid]["class_name"] for sid in ids))
    train_times = [by_id[sid]["date_time_raw"] for sid in train_ids]
    test_times = [by_id[sid]["date_time_raw"] for sid in test_ids]
    result["chronological_boundary"] = {"train_latest":max(train_times), "test_earliest":min(test_times),
                                         "strict":max(train_times)<min(test_times)}
    check_split(records, result)
    return result


def check_split(records, split):
    train, test = set(split["train_ids"]), set(split["test_ids"])
    expected = {r["sample_id"] for r in records}
    if train & test or train | test != expected:
        raise ValueError("Solapamiento o cobertura incompleta")
    if len(train) != len(split["train_ids"]) or len(test) != len(split["test_ids"]):
        raise ValueError("IDs repetidos en split")
    for key in ("signal_sha256", "date_time_raw"):
        values_train = {r[key] for r in records if r["sample_id"] in train}
        values_test = {r[key] for r in records if r["sample_id"] in test}
        if values_train & values_test:
            raise ValueError(f"Fuga por {key}")
    if {split["group_by_id"][sid] for sid in train} & {split["group_by_id"][sid] for sid in test}:
        raise ValueError("Grupo repartido entre train/test")


def forward_group_folds(split, n_splits=5):
    train = set(split["train_ids"])
    groups = [g for g in split["groups"] if set(g["sample_ids"]) <= train]
    prefix = len(groups)//2
    remaining = len(groups)-prefix
    if remaining < n_splits:
        raise ValueError("Insuficientes grupos para CV progresiva")
    folds = []
    for k in range(n_splits):
        start = prefix + k*remaining//n_splits
        stop = prefix + (k+1)*remaining//n_splits
        fit = [sid for g in groups[:start] for sid in g["sample_ids"]]
        val = [sid for g in groups[start:stop] for sid in g["sample_ids"]]
        folds.append({"fold":k, "train_ids":fit, "validation_ids":val})
    return folds


def check_folds(records, split):
    by_id = {r["sample_id"]:r for r in records}
    allowed = set(split["train_ids"])
    seen = set()
    for fold in split["validation_folds"]:
        fit,val = set(fold["train_ids"]),set(fold["validation_ids"])
        if not fit or not val or fit & val or not (fit | val <= allowed) or seen & val:
            raise ValueError("CV contiene solapamiento, test, repetición o conjunto vacío")
        for key in ("signal_sha256","date_time_raw"):
            if {by_id[s][key] for s in fit} & {by_id[s][key] for s in val}:
                raise ValueError(f"Fuga en CV por {key}")
        if {split["group_by_id"][s] for s in fit} & {split["group_by_id"][s] for s in val}:
            raise ValueError("Grupo repartido entre fit/validación")
        if max(by_id[s]["date_time_raw"] for s in fit) >= min(by_id[s]["date_time_raw"] for s in val):
            raise ValueError("CV no respeta orden temporal estricto")
        seen |= val
