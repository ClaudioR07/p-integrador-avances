"""Cargar exclusivamente IDs solicitados y verificar hashes originales."""
from pathlib import Path
from datasets.loader import read_spectrum, validate_spectrum


def load_ids(records, ids):
    by_id = {r["sample_id"]:r for r in records}
    signals, labels = [], []
    for sid in ids:
        row = by_id[sid]
        spectrum = read_spectrum(Path(row["path"]))
        if spectrum.sha256 != row["csv_sha256"] or validate_spectrum(spectrum):
            raise ValueError(f"Original modificado o inválido: {row['path']}")
        signals.append(spectrum.signal)
        labels.append(row["class_index"])
    return signals, labels
