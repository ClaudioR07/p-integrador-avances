"""Auditoría real de originales; biblioteca estándar, sin alterar CSV."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import math
import statistics
import struct

from datasets.loader import CLASS_NAMES, allowed_files, read_spectrum, validate_spectrum
from utils.provenance import new_run, save_json, file_hash


def relative_distance(a, b):
    # Distancia simétrica; amplitud conservada, sin desplazar ni normalizar curvas.
    numerator = sum((x-y)**2 for x, y in zip(a, b))
    denominator = (sum(x*x for x in a) + sum(y*y for y in b)) / 2
    return math.sqrt(numerator / denominator) if denominator else 0.0


def main():
    out = new_run("auditoria", {"near_duplicate_threshold": .01, "screen_stride": 20,
                               "date_format_assumption": "%y-%m-%d/%H:%M"})
    records, spectra, failures, metadata_values = [], [], [], defaultdict(Counter)
    for label, path in allowed_files():
        try:
            s = read_spectrum(path)
            issues = validate_spectrum(s)
            timestamp = s.metadata.get("Date/Time", [[""]])[0][0]
            try:
                parsed_time = datetime.strptime(timestamp, "%y-%m-%d/%H:%M").isoformat()
            except ValueError:
                parsed_time = ""
                issues.append("fecha_no_interpretada")
            for key, values in s.metadata.items():
                if key not in ("File", "Date/Time"):
                    metadata_values[key][str(values)] += 1
            relative = path.as_posix()
            numeric_hash = hashlib.sha256(struct.pack(f"<{len(s.signal)}d", *s.signal)).hexdigest()
            row = {"sample_id": hashlib.sha256(relative.encode()).hexdigest()[:24], "class_index": label,
                   "class_name": CLASS_NAMES[label], "path": relative, "csv_sha256": s.sha256,
                   "signal_sha256": numeric_hash, "date_time_raw": timestamp, "date_time_assumed": parsed_time,
                   "n_points": len(s.signal), "wavelength_min": min(s.wavelength), "wavelength_max": max(s.wavelength),
                   "signal_min": min(s.signal), "signal_max": max(s.signal),
                   "nonfinite_count": sum(not math.isfinite(v) for v in s.wavelength+s.signal),
                   "nonpositive_signal_count": sum(v <= 0 for v in s.signal), "issues": ";".join(issues),
                   "metadata": s.metadata}
            records.append(row)
            if not issues:
                spectra.append((row, s.signal))
        except Exception as exc:
            failures.append({"path": str(path), "error": repr(exc)})
    save_json(out / "manifest.json", records)
    with (out / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in records[0] if k != "metadata"])
        writer.writeheader()
        writer.writerows({k: v for k, v in r.items() if k != "metadata"} for r in records)
    exact = defaultdict(list)
    exact_bytes = defaultdict(list)
    for row in records:
        exact[row["signal_sha256"]].append(row["sample_id"])
        exact_bytes[row["csv_sha256"]].append(row["sample_id"])
    duplicates = [ids for ids in exact.values() if len(ids) > 1]
    near, nearest = [], {}
    # Cota inferior exacta: errores en 101 puntos / energía TOTAL.
    # Si la cota excede el umbral no puede existir un casi duplicado completo.
    # Esta pantalla no descarta ningún par por debajo del umbral definido.
    energies = [sum(v*v for v in y) for _, y in spectra]
    for i, (row, signal) in enumerate(spectra):
        coarse = signal[::20]
        best = (float("inf"), None)
        for j in range(i):
            other, values = spectra[j]
            d = relative_distance(coarse, values[::20])
            partial_error = sum((a-b)**2 for a,b in zip(coarse, values[::20]))
            denominator = (energies[i]+energies[j])/2
            if partial_error < .01**2 * denominator or denominator == 0:
                full = relative_distance(signal, values)
                if full < .01:
                    near.append({"a": row["sample_id"], "b": other["sample_id"], "relative_l2": full,
                                 "same_class": row["class_index"] == other["class_index"]})
            if row["class_index"] == other["class_index"] and d < best[0]:
                best = (d, other["sample_id"])
        if best[1]:
            nearest[row["sample_id"]] = {"screen_relative_l2": best[0], "previous_sample_id": best[1]}
    temporal = {}
    def lag_correlation(values):
        a, b = values[:-1], values[1:]
        ma, mb = statistics.mean(a), statistics.mean(b)
        numerator = sum((x-ma)*(y-mb) for x,y in zip(a,b))
        denominator = math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
        return numerator/denominator if denominator else None
    for label, name in enumerate(CLASS_NAMES):
        items = sorted((r for r in records if r["class_index"] == label), key=lambda r: r["date_time_assumed"])
        dates = Counter(r["date_time_raw"] for r in items)
        valid = [datetime.fromisoformat(r["date_time_assumed"]) for r in items if r["date_time_assumed"]]
        gaps = [(b-a).total_seconds() for a,b in zip(valid,valid[1:])]
        series = [(r, y) for r,y in spectra if r["class_index"] == label]
        series.sort(key=lambda item: (item[0]["date_time_assumed"],item[0]["path"]))
        distances = [relative_distance(a[1],b[1]) for a,b in zip(series,series[1:])]
        temporal[name] = {"n": len(items), "first_assumed": min(valid).isoformat() if valid else None,
                          "last_assumed": max(valid).isoformat() if valid else None,
                          "timestamp_counts": dict(dates), "distinct_timestamps": len(dates),
                          "gaps_seconds": gaps, "adjacent_relative_l2_median": statistics.median(distances) if distances else None,
                          "lag1_mean_signal_by_time": lag_correlation([statistics.mean(y) for _,y in series]),
                          "lag1_peak_signal_by_time": lag_correlation([max(y) for _,y in series]),
                          "dates_raw": sorted({r["date_time_raw"].split('/')[0] for r in items})}
    by_id = {r["sample_id"]:r for r in records}
    conflicts = [{"group": i, "sample_id": sid, "class_name": by_id[sid]["class_name"],
                  "path": by_id[sid]["path"], "date_time_raw": by_id[sid]["date_time_raw"],
                  "signal_sha256": by_id[sid]["signal_sha256"]}
                 for i, ids in enumerate(duplicates,1) for sid in ids]
    with (out / "duplicate_conflicts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group","sample_id","class_name","path","date_time_raw","signal_sha256"])
        writer.writeheader()
        writer.writerows(conflicts)
    summary = {"counts": dict(Counter(r["class_name"] for r in records)), "total": len(records),
               "valid": len(spectra), "failures": failures, "issues": [r for r in records if r["issues"]],
               "dimensions": dict(Counter(r["n_points"] for r in records)),
               "signal_range": [min(r["signal_min"] for r in records),max(r["signal_max"] for r in records)],
               "nonfinite_count": sum(r["nonfinite_count"] for r in records),
               "nonpositive_count": sum(r["nonpositive_signal_count"] for r in records),
               "exact_csv_duplicates": [v for v in exact_bytes.values() if len(v)>1],
               "exact_signal_duplicates": duplicates, "near_duplicate_pairs": near,
               "near_duplicate_method": "Exhaustivo para relative_l2 <0.01, sin normalización/desplazamiento: cota inferior con error parcial y energía total, confirmación en 2001 puntos.",
               "temporal": temporal, "instrument_metadata_values": {k:dict(v) for k,v in metadata_values.items()},
               "date_warning": "26-07-22 admite YY-MM-DD (2026-07-22) y DD-MM-YY (2022-07-26). Fecha asumida solo para orden; zona horaria desconocida. Requiere confirmación.",
               "manifest_sha256": file_hash(out / "manifest.json"),
               "protocol_status": "PENDIENTE: las fechas no identifican sesiones físicas independientes"}
    save_json(out / "audit.json", summary)
    save_json(out / "screen_nearest.json", nearest)
    print(f"Auditoría: {out}; originales={len(records)}; válidos={len(spectra)}; fallos={len(failures)}")
    print(f"Duplicados numéricos exactos={len(duplicates)}; pares casi duplicados confirmados={len(near)}")
    for name, data in temporal.items():
        print(name, data["first_assumed"], data["last_assumed"], "horas distintas:",data["distinct_timestamps"], "L2 adyacente:",data["adjacent_relative_l2_median"])
    if failures or len(spectra) != len(records):
        raise SystemExit("Auditoría con anomalías: no continuar al entrenamiento")


if __name__ == "__main__":
    main()
