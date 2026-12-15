"""Exportar una entrega mínima verificable; nunca incluir originales ni binarios."""
from pathlib import Path
import argparse
import ast
import json
import re
import shutil
import subprocess
import zipfile

from utils.provenance import file_hash, new_run, save_json


REFERENCE = Path("artifacts/results/P020_20261013-172533/design.json")
ENTRIES = ["docs/programas/001_auditoria.py", "docs/programas/002_baseline.py", "docs/programas/003_resnet50.py",
           "experiments/preparar_resnet.py", "experiments/congelar_comparacion.py",
           "experiments/evaluar_test_final.py", "experiments/reportar_comparacion.py",
           "experiments/analizar_sobreajuste.py"]
README = """# Avances reproducibles: clasificación de espectros de flexión

Proyecto Integrador de Reyes Núñez Claudio César con el Dr. Miguel Torres Cisneros.

## Leer los avances

- [Reporte científico, resultados e hiperparámetros](report/avances.md).
- [Bitácora científica](docs/bitacora.md).
- [Índice de programas](docs/indice_programas.md).

Se comparan SVM y Random Forest sobre 2001 puntos originales y características ResNet-50 congeladas. La semilla es 20261013; las configuraciones y particiones originales están incluidas. La separación es temporal y por grupos inferidos; no prueba independencia entre adquisiciones. El test ya observado se reutiliza solo para reproducir resultados.

## Ejecutar y reproducir

Entorno comprobado: Linux, CPU, Python 3.13.5. En Windows se requiere WSL/Linux para esta receta. Desde la raíz de esta entrega, colocar únicamente las seis carpetas originales siguientes en data/raw/IA/:

```text
Espectro 0mm/
Espectro 0.3mm/
Espectro 0.5mm/
Espectro 1mm/
Espectro 1.5mm/
Espectro 2mm/
```

Son 100 CSV por clase, 600 en total. Los CSV se leen sin modificarlos y sus hashes se contrastan con los manifiestos. Comparativas/ queda excluida. Los datos originales no se distribuyen en este repositorio; usar los originales entregados por el asesor.

Con Python 3.13 instalado:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock.txt
export PROJECT_PYTHON="$PWD/.venv/bin/python"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
bash scripts/reproducir_avances.sh
```

La entrada descarga pesos oficiales de ResNet-50 si faltan (aproximadamente 103 MB), genera las curvas y características, reentrena ambos métodos en ambas cohortes, selecciona por CV y repite el test conocido. No requiere modelos, imágenes ni embeddings previos.

Al terminar imprime la ubicación del reporte nuevo. Esa carpeta contiene comparison.json, tablas CSV, matrices, replicacion.json y enlaces técnicos a los parámetros efectivos y al diagnóstico de entrenamiento. Se conservan las referencias originales. replicacion.json contrasta 3584 predicciones CV y 960 de test; una diferencia se registra y hace terminar la comparación con error. No debe corregirse ajustando contra test.

## Verificar archivos y consultar resultados sin entrenar

```bash
sha256sum --check MANIFEST.sha256
export PROJECT_PYTHON="$PWD/.venv/bin/python"
bash scripts/run_registered.sh experiments/reportar_comparacion.py --design artifacts/results/P020_20261013-172533/design.json --test artifacts/results/P022_20261013-172601 --preserve-report
```

El segundo comando regenera tablas y figuras desde métricas guardadas, sin entrenamiento ni inferencia nueva. El reporte científico también enlaza las predicciones de entrenamiento y los hiperparámetros originales ya calculados. Los programas numerados llaman a módulos auxiliares incluidos.

La entrega contiene código y referencias congeladas, no el entorno, datos, cachés ni el historial completo del proyecto. La versión y hashes están en entrega.json y MANIFEST.sha256. Los resultados no demuestran mayor sensibilidad física del instrumento; las unidades y la estructura de adquisición siguen pendientes.
"""


def source_dependencies(entries):
    pending, included = list(map(Path, entries)), set()
    while pending:
        path = pending.pop()
        if path in included:
            continue
        included.add(path)
        for parent in path.parents:
            initializer = parent / "__init__.py"
            if initializer.is_file():
                pending.append(initializer)
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
            for name in names:
                module = Path(*name.split("."))
                for candidate in (module.with_suffix(".py"), module / "__init__.py"):
                    if candidate.is_file():
                        pending.append(candidate)
    return included


def export_files():
    files = source_dependencies(ENTRIES)
    files.update(map(Path, ["requirements.lock.txt", "report/avances.md", "docs/bitacora.md",
                           "docs/indice_programas.md", "configs/sesion02_principal.json", "configs/sesion02_sensibilidad.json",
                           "scripts/run_registered.sh", "scripts/reproducir_avances.sh"]))
    design = json.loads(REFERENCE.read_text())
    files.update([REFERENCE, REFERENCE.parent / "test_access_receipt.json"])
    for methods in design["cohorts"].values():
        for info in methods.values():
            directory = Path(info["run_dir"])
            files.update(directory / name for name in ("selected.json", "cv_metrics.json", "cv_predictions.csv"))
            split_path = Path(info["selection"]["config"]["protocol"]["split_path"])
            split = json.loads(split_path.read_text())
            files.update([split_path, Path(split["manifest_path"])])
    test = Path(json.loads((REFERENCE.parent / "test_access_receipt.json").read_text())["results_dir"])
    files.update(test / name for name in ("test_metrics.json", "test_predictions.csv", "test_completed.json"))
    comparison = Path("artifacts/results/P024_20261013-172940")
    files.update(comparison / name for name in ("comparison.json", "comparacion_cv.csv", "comparacion_test.csv", "clases_cv.csv", "clases_test.csv"))
    # Conservar exactamente la evidencia enlazada en documentos académicos.
    for document in (Path("report/avances.md"), Path("docs/indice_programas.md"), Path("docs/bitacora.md")):
        for target in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            if "://" not in target and not target.startswith("#"):
                files.add(Path((document.parent / target.split("#")[0]).resolve().relative_to(Path.cwd())))
    for path in files:
        if path.is_absolute() or ".." in path.parts or path.is_symlink() or not path.is_file():
            raise ValueError(f"Entrada de entrega inválida: {path}")
        if path.name.lower() == "claude.md" or path.parts[0] == "data" or path.suffix in (".joblib", ".pth", ".npz", ".npy"):
            raise ValueError(f"La entrega no permite datos ni binarios: {path}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    out = new_run("entrega", {key: str(value) for key, value in vars(args).items()})
    files = export_files()
    if args.validation:
        files.add(args.validation.resolve().relative_to(Path.cwd()))
    args.destination.mkdir(parents=True, exist_ok=False)
    for path in sorted(files):
        target = args.destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    (args.destination / "README.md").write_text(README)
    index = args.destination / "docs/indice_programas.md"
    text = index.read_text().split("Los identificadores históricos")[0]
    index.write_text(text + "El historial completo se conserva en el proyecto de trabajo. Esta entrega incluye únicamente código y referencias necesarias para la comparación presentada.\n")
    artifact_dirs = sorted({Path(*path.parts[:3]) for path in files if path.parts[0] == "artifacts"})
    ignore = ["/CLAUDE.md", ".venv/", "venv/", ".env", "__pycache__/", "*.py[cod]", ".idea/", ".vscode/", "/data/", "/artifacts/*", "!/artifacts/results/", "!/artifacts/figures/", "/artifacts/results/*", "/artifacts/figures/*"]
    ignore += [f"!/{path.as_posix()}/" for path in artifact_dirs]
    (args.destination / ".gitignore").write_text("\n".join(ignore) + "\n")
    (args.destination / ".gitattributes").write_text("# Conservar bytes y hashes de referencias congeladas en cualquier clon.\n* -text\n")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    metadata = {"source_commit": commit, "source_sha256": {str(path):file_hash(path) for path in sorted(files)},
                "reference_design_sha256": file_hash(REFERENCE), "raw_data_included": False,
                "pretrained_weights_included": False, "external_data": "600 CSV originales de seis clases", "validation": None}
    if args.validation:
        validation = json.loads(args.validation.read_text())
        if not validation["success"]:
            raise ValueError("La validación de entrega no fue satisfactoria")
        validation_relative = args.validation.resolve().relative_to(Path.cwd())
        target = args.destination / validation_relative
        # Las actualizaciones de presentación no cambian el código/configuración probado.
        for relative,digest in validation["package_sha256"].items():
            path = Path(relative)
            if path.suffix in (".py", ".sh", ".csv") or path.parts[0] == "configs" or path.name == "requirements.lock.txt":
                if file_hash(args.destination / path) != digest:
                    raise ValueError("Código o configuración diferente de la entrega validada: " + relative)
        metadata["validation"] = {"path":str(validation_relative), "sha256":file_hash(target),
                                  "scientific_code_and_config_match":True}
        with (args.destination / "README.md").open("a") as stream:
            stream.write(f"\n**Comprobación de esta entrega:** [verificación desde una copia limpia]({validation_relative.as_posix()}). Se usó el entorno CPU local y una caché de embeddings inicialmente vacía; no representa otro equipo ni otra adquisición.\n")
    save_json(args.destination / "entrega.json", metadata)
    exported = sorted(path for path in args.destination.rglob("*") if path.is_file())
    hashes = {path.relative_to(args.destination).as_posix():file_hash(path) for path in exported}
    (args.destination / "MANIFEST.sha256").write_text("".join(f"{digest}  {path}\n" for path,digest in hashes.items()))
    for document in args.destination.rglob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            if "://" not in target and not target.startswith("#") and not (document.parent / target.split("#")[0]).exists():
                raise ValueError(f"Enlace roto: {document} -> {target}")
    if args.zip:
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in exported + [args.destination / "MANIFEST.sha256"]:
                info = zipfile.ZipInfo((Path(args.destination.name) / path.relative_to(args.destination)).as_posix(), date_time=(2026,10,14,0,0,0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes())
    save_json(out / "entrega.json", {"destination": str(args.destination), "files": len(exported)+1,
              "bytes": sum(path.stat().st_size for path in exported), "zip": str(args.zip) if args.zip else None,
              "zip_sha256": file_hash(args.zip) if args.zip else None, "source_files":len(files)})
    print("Entrega:", args.destination, "Archivos:", len(exported)+1, "ZIP:", args.zip, flush=True)


if __name__ == "__main__":
    main()
