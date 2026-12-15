"""Relectura de hashes originales/PNG y figuras de auditoría con datos reales."""
from pathlib import Path
import argparse
import json
import struct
import zlib

from datasets.loader import CLASS_NAMES, allowed_files
from utils.provenance import new_run, save_json, file_hash, verify_historical_sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--images",type=Path,required=True)
    args = parser.parse_args()
    out = new_run("verificacion",{"audit":str(args.audit),"images":str(args.images)})
    records = json.loads((args.audit/"manifest.json").read_text())
    manifest = json.loads(args.images.read_text())
    by_path = {r["path"]:r for r in records}
    mismatches = []
    found = []
    for label,path in allowed_files():
        found.append(path.as_posix())
        if path.as_posix() not in by_path or file_hash(path) != by_path[path.as_posix()]["csv_sha256"]:
            mismatches.append(str(path))
    if set(found) != set(by_path):
        mismatches.append("Cobertura de originales distinta del manifiesto")
    png_issues = []
    for row in manifest["images"]:
        path = Path(row["path"])
        raw = path.read_bytes()
        if file_hash(path) != row["sha256"] or raw[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II",raw[16:24]) != (224,224):
            png_issues.append(str(path))
            continue
        cursor, chunks, compressed = 8, [], []
        while cursor<len(raw):
            size = struct.unpack(">I",raw[cursor:cursor+4])[0]
            name = raw[cursor+4:cursor+8]
            payload = raw[cursor+8:cursor+8+size]
            expected = struct.unpack(">I",raw[cursor+8+size:cursor+12+size])[0]
            if zlib.crc32(name+payload)&0xffffffff != expected:
                png_issues.append(f"CRC: {path}")
            chunks.append(name)
            if name==b"IDAT":
                compressed.append(payload)
            cursor += size+12
        if chunks != [b"IHDR",b"IDAT",b"IEND"] or len(zlib.decompress(b"".join(compressed))) != 224*(1+3*224):
            png_issues.append(f"Contenido PNG: {path}")
    fig = Path("artifacts/figures") / out.name
    fig.mkdir(parents=True,exist_ok=False)
    # Cronología en minutos: fechas ambiguas, pero HH:MM se conserva sin conversión.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="300" viewBox="0 0 1000 300">',
           '<rect width="1000" height="300" fill="white"/>',
           '<text x="20" y="25" font-size="16">Auditoría: horas de adquisición de los 600 originales; fecha y zona pendientes</text>']
    for k,name in enumerate(CLASS_NAMES):
        y = 60+32*k
        svg.append(f'<text x="20" y="{y+4}" font-size="14">Clase {name}</text>')
        for r in records:
            if r["class_name"] != name:
                continue
            hour,minute = map(int,r["date_time_raw"].split('/')[1].split(':'))
            x = 100+(hour*60+minute)/480*850
            svg.append(f'<circle cx="{x:.3f}" cy="{y}" r="2" fill="#333"/>')
    for h in range(9):
        x = 100+h/8*850
        svg.append(f'<text x="{x}" y="275" font-size="12">{h:02}:00</text>')
    svg.append('</svg>')
    (fig/"cronologia.svg").write_text("\n".join(svg))
    snapshot_issues, snapshot_count = [], verify_historical_sources()
    save_json(out/"verification.json",{"n_raw_verified":len(found),"raw_hash_mismatches":mismatches,
              "n_png_verified":len(manifest["images"]),"png_issues":png_issues,
              "snapshot_files_verified":snapshot_count,"snapshot_hash_mismatches":snapshot_issues,
              "source_manifest_sha256":file_hash(args.audit/"manifest.json"),"images_manifest_sha256":file_hash(args.images),
              "timeline_figure":str(fig/"cronologia.svg")})
    print("Verificados:",len(found),"CSV y",len(manifest["images"]),"PNG; cambios de originales:",len(mismatches),"fallos PNG:",len(png_issues))
    print("Archivos congelados verificados:",snapshot_count,"; hashes diferentes:",len(snapshot_issues))
    if mismatches or png_issues or snapshot_issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
