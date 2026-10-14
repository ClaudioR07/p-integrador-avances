"""Congelar selección por CV y todos los modelos antes de acceder al test."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json

from experiments.exp01_baseline_directo import load_protocol
from utils.provenance import new_run, save_json, file_hash


def main():
    parser = argparse.ArgumentParser()
    for name in ("baseline-main","resnet-main","baseline-sensitivity","resnet-sensitivity"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--replication-of", type=Path,
                        help="Identificar una repetición de un diseño y test ya observados")
    args = parser.parse_args()
    out = new_run("freeze")
    runs = {"principal":{"directo":args.baseline_main,"resnet":args.resnet_main},
            "sensibilidad":{"directo":args.baseline_sensitivity,"resnet":args.resnet_sensitivity}}
    design = {"status":"congelado_antes_de_test","frozen_utc":datetime.now(timezone.utc).isoformat(),
              "selection":"media F1 macro de cinco folds progresivos; selección por familia",
              "class_order":["0","0.3","0.5","1","1.5","2"],"cohorts":{},
              "test_usage":"Una evaluación conjunta de ocho modelos preseleccionados; ninguna decisión posterior basada en test",
              "limitations":["Grupos inferidos, posible sesión física única","CV principal incluye contradicciones; sensibilidad definida antes del test"]}
    if args.replication_of:
        design["replication"] = {"reference_design":str(args.replication_of),
                                 "reference_sha256":file_hash(args.replication_of),
                                 "scope":"Repetición del protocolo y test ya observados; no validación independiente nueva"}
        design["test_usage"] = "Replicación sin cambiar hiperparámetros ni usar test para selección nueva"
    for cohort,methods in runs.items():
        design["cohorts"][cohort] = {}
        reference_ids = None
        reference_folds = None
        for method,directory in methods.items():
            selection = json.loads((directory/"selected.json").read_text())
            config = selection["config"]
            split = json.loads(Path(config["protocol"]["split_path"]).read_text())
            records = json.loads(Path(split["manifest_path"]).read_text())
            from datasets.splits import check_split, check_folds
            check_split(records,split)
            check_folds(records,split)
            if selection["test_status"] != "no_evaluado" or selection["train_ids"] != split["train_ids"]:
                raise ValueError("Selección consultó test o usó otros IDs de train")
            if file_hash(config["protocol"]["split_path"]) != selection["split_sha256"]:
                raise ValueError("Split cambió después de CV")
            if reference_ids is None:
                reference_ids,reference_folds = split["test_ids"],split["validation_folds"]
            if split["test_ids"] != reference_ids or split["validation_folds"] != reference_folds:
                raise ValueError("Métodos usan distintos IDs/folds")
            metrics = json.loads((directory/"cv_metrics.json").read_text())
            for family,name in selection["selected"].items():
                if metrics[name]["f1_macro"]["mean"] != max(m["f1_macro"]["mean"] for n,m in metrics.items() if n.startswith(family)):
                    raise ValueError("Modelo no seleccionado por criterio predefinido")
            for file in selection["model_files"].values():
                if file_hash(file["path"]) != file["sha256"]:
                    raise ValueError("Modelo cambió después de CV")
            design["cohorts"][cohort][method] = {"run_dir":str(directory),"selection_path":str(directory/"selected.json"),
                 "selection_sha256":file_hash(directory/"selected.json"),"cv_metrics_sha256":file_hash(directory/"cv_metrics.json"),
                 "cv_predictions_sha256":file_hash(directory/"cv_predictions.csv"),"selection":selection}
    path = out/"design.json"
    save_json(path,design)
    path.chmod(0o444)
    print("Diseño congelado:",path,"SHA-256:",file_hash(path),flush=True)


if __name__ == "__main__":
    main()
