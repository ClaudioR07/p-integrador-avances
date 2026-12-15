"""Ejecutar la entrega aislada, con CSV de solo lectura y sin caché previa."""
from pathlib import Path
import argparse
import csv
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
import time

from datasets.loader import CLASS_DIRS
from utils.provenance import file_hash, new_run, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()
    out = new_run("verificar_entrega", {"package":str(package)})
    hashes = {}
    for line in (package / "MANIFEST.sha256").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        if file_hash(package / relative) != digest:
            raise ValueError("Entrega alterada: " + relative)
        hashes[relative] = digest
    for line in (package / "requirements.lock.txt").read_text().splitlines():
        name, version = line.split("==", 1)
        if importlib.metadata.version(name) != version:
            raise ValueError("Ambiente distinto del lock: " + name)
    if (package / ".venv").exists() or (package / "data/features").exists():
        raise ValueError("La comprobación debe comenzar sin entorno ni caché dentro de la entrega")
    raw = package / "data/raw/IA"
    raw.mkdir(parents=True, exist_ok=False)
    for folder in CLASS_DIRS:
        source = (Path("data/raw/IA") / folder).resolve()
        (raw / folder).symlink_to(source, target_is_directory=True)
    checkpoint = Path("artifacts/models/pretrained/resnet50-11ad3fa6.pth")
    copied_checkpoint = package / checkpoint
    copied_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, copied_checkpoint)
    if file_hash(checkpoint) != file_hash(copied_checkpoint):
        raise ValueError("Pesos de comprobación inconsistentes")
    environment = dict(os.environ, PROJECT_PYTHON=sys.executable, PYTHONPATH=str(package),
                       PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    start = time.perf_counter()
    process = subprocess.Popen(["bash", "scripts/reproducir_avances.sh"], cwd=package, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    report_path, design_path = None, None
    with (out / "clean_execution.log").open("w") as log:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            if line.startswith("Reporte reproducido: "):
                report_path = package / line.removeprefix("Reporte reproducido: ").strip()
            if line.startswith("Diseño: "):
                design_path = package / line.removeprefix("Diseño: ").strip()
    status = process.wait()
    if status or report_path is None or design_path is None:
        save_json(out / "validation.json", {"success":False, "returncode":status, "package":str(package)})
        raise ValueError("La entrega falló; consultar clean_execution.log")
    replication = json.loads((report_path.parent / "replicacion.json").read_text())
    report_metadata = json.loads((report_path.parent / "report_artifacts.json").read_text())
    diagnostic = json.loads((package / report_metadata["diagnostic_path"]).read_text())
    reference = json.loads((package / "artifacts/results/AUX_analizar_sobreajuste_20261013-182354-421351/diagnostico.json").read_text())
    train_match = all(math.isclose(values["train"][key], reference["metrics"][method]["train"][key], rel_tol=0, abs_tol=1e-12)
                      for method,values in diagnostic["metrics"].items()
                      for key in ("accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro"))
    with (package / report_metadata["diagnostic_path"]).with_name("train_predictions.csv").open() as stream:
        train_rows = list(csv.DictReader(stream))
    reference_predictions = package / "artifacts/results/AUX_analizar_sobreajuste_20261013-182354-421351/train_predictions.csv"
    with reference_predictions.open() as stream:
        reference_rows = list(csv.DictReader(stream))
    train_predictions_match = train_rows == reference_rows
    design = json.loads(design_path.read_text())
    newly_extracted, stored_models = 0, {}
    for cohort,methods in design["cohorts"].items():
        for method,info in methods.items():
            directory = package / info["run_dir"]
            destination = out / "results" / directory.name
            destination.mkdir(parents=True)
            for path in directory.glob("*"):
                if path.is_file() and path.suffix in (".json", ".csv", ".log"):
                    shutil.copyfile(path, destination / path.name)
            for candidate,model in info["selection"]["model_files"].items():
                destination = Path("artifacts/models") / out.name / cohort / method / f"{candidate}.joblib"
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(package / model["path"], destination)
                stored_models[str(destination)] = file_hash(destination)
            if method == "resnet":
                for path in directory.glob("representation_fold*.json"):
                    metadata = json.loads(path.read_text())
                    newly_extracted += sum(item["n_new"] for item in metadata["extraction"])
                newly_extracted += info["selection"]["full_train_extraction"]["n_new"]
    for directory in (report_path.parent, design_path.parent,
                      package / report_metadata["diagnostic_path"].replace("/diagnostico.json", ""),
                      package / report_metadata["parameters_path"].replace("/hiperparametros.json", "")):
        destination = out / "results" / directory.name
        destination.mkdir(exist_ok=True)
        for path in directory.glob("*"):
            if path.is_file() and path.suffix in (".json", ".csv", ".log", ".md"):
                shutil.copyfile(path, destination / path.name)
    unchanged = all(file_hash(package / relative) == digest for relative,digest in hashes.items())
    validation = {"success":bool(replication["success"] and train_match and train_predictions_match and unchanged and newly_extracted > 0),
                  "package":str(package), "package_sha256":hashes, "locked_environment_matches":True,
                  "python":sys.version, "interpreter":sys.executable, "device":"cpu",
                  "external_environment_reused":True, "original_csv_read_without_copying":True,
                  "raw_uploaded":False, "official_weights_supplied_locally":True,
                  "weights_sha256":file_hash(copied_checkpoint), "cache_initially_empty":True,
                  "new_embeddings_extracted":newly_extracted, "n_models_retrained":len(stored_models),
                  "model_sha256":stored_models, "package_unchanged":unchanged,
                  "cv_predictions_match":replication["n_cv_predictions_compared"],
                  "test_predictions_match":replication["n_test_predictions_compared"],
                  "train_predictions_match":train_predictions_match, "n_train_predictions":len(train_rows),
                  "train_metrics_match":train_match, "metric_absolute_tolerance":1e-12,
                  "seconds":time.perf_counter()-start,
                  "scope":"Copia limpia y caché nueva en el entorno local; no equipo ni adquisición independientes"}
    save_json(out / "validation.json", validation)
    if not validation["success"]:
        raise ValueError("Diferencias en la entrega; conservar evidencia y no ajustar con test")
    print("Entrega limpia verificada:", out / "validation.json", flush=True)


if __name__ == "__main__":
    main()
