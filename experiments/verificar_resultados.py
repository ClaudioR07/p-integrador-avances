"""Verificación independiente de predicciones, folds, embeddings, hashes y ambiente."""
from collections import defaultdict
from pathlib import Path
import argparse
import ast
import csv
import importlib.metadata
import json
import subprocess
import sys

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

from datasets.loader import allowed_files
from datasets.splits import check_split, check_folds
from utils.provenance import new_run, save_json, file_hash, verify_historical_sources, resolve_archived_path


def verify_metrics(rows,expected,by_id):
    truth = [int(r["true_index"]) for r in rows]
    prediction = [int(r["predicted_index"]) for r in rows]
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Predicciones repetidas para una misma partición/modelo")
    for row in rows:
        if int(row["true_index"]) != by_id[row["sample_id"]]["class_index"]:
            raise ValueError("Etiqueta real diferente de la fuente original")
        scores = np.asarray(json.loads(row["scores"]))
        if scores.shape != (6,) or not np.isfinite(scores).all() or json.loads(row["score_class_indices"]) != list(range(6)):
            raise ValueError("Scores incompatibles con seis clases")
        if row["score_kind"]=="predict_proba" and (scores.min()<0 or scores.max()>1 or not np.isclose(scores.sum(),1)):
            raise ValueError("Probabilidades RF inválidas")
    report = classification_report(truth,prediction,labels=list(range(6)),output_dict=True,zero_division=0)
    for key,value in (("accuracy",accuracy_score(truth,prediction)),("balanced_accuracy",balanced_accuracy_score(truth,prediction)),
                      ("precision_macro",report["macro avg"]["precision"]),("recall_macro",report["macro avg"]["recall"]),
                      ("f1_macro",report["macro avg"]["f1-score"])):
        np.testing.assert_allclose(expected[key],value,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(expected["confusion_matrix"],confusion_matrix(truth,prediction,labels=list(range(6))))
    for index,name in enumerate(expected["class_order"]):
        for ours,theirs in (("precision","precision"),("recall","recall"),("f1","f1-score"),("support","support")):
            np.testing.assert_allclose(expected["per_class"][name][ours],report[str(index)][theirs],rtol=0,atol=1e-12)
    if expected["critical_errors"] != {"0.3_to_0.5":expected["confusion_matrix"][1][2],"0.5_to_0.3":expected["confusion_matrix"][2][1]}:
        raise ValueError("Dirección de confusión crítica incorrecta")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design",type=Path,required=True)
    parser.add_argument("--test",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    out = new_run("verificacion_resultados",{"design":str(args.design),"test":str(args.test),"report":str(args.report)})
    design = json.loads(args.design.read_text())
    reference = design["cohorts"]["principal"]["directo"]["selection"]
    split = json.loads(Path(reference["config"]["protocol"]["split_path"]).read_text())
    original_records = json.loads(Path(split["manifest_path"]).read_text())
    by_id = {r["sample_id"]:r for r in original_records}
    by_path = {r["path"]:r for r in original_records}
    raw_verified = []
    for label,path in allowed_files():
        if file_hash(path) != by_path[path.as_posix()]["csv_sha256"] or label != by_path[path.as_posix()]["class_index"]:
            raise ValueError(f"Original/etiqueta modificado: {path}")
        raw_verified.append(str(path))
    if set(raw_verified) != set(by_path):
        raise ValueError("Cobertura de originales incompleta")
    metric_groups,feature_files,inventory = 0,[],set()
    for cohort,methods in design["cohorts"].items():
        for method,information in methods.items():
            selection = information["selection"]
            directory = Path(information["run_dir"])
            current = json.loads(Path(selection["config"]["protocol"]["split_path"]).read_text())
            records = json.loads(Path(current["manifest_path"]).read_text())
            check_split(records,current)
            check_folds(records,current)
            with (directory/"cv_predictions.csv").open() as f:
                predictions = list(csv.DictReader(f))
            groups = defaultdict(list)
            for row in predictions:
                groups[(row["candidate"],int(row["fold"]))].append(row)
            for (candidate,fold),rows in groups.items():
                if {r["sample_id"] for r in rows} != set(current["validation_folds"][fold]["validation_ids"]):
                    raise ValueError("CV no corresponde a IDs congelados")
                metrics = json.loads((directory/f"{candidate}_fold{fold}.json").read_text())
                verify_metrics(rows,metrics,by_id)
                metric_groups += 1
            if method=="resnet":
                features = Path("data/features")/directory.name
                for fold in current["validation_folds"]:
                    for role,key in (("train","train_ids"),("validation","validation_ids")):
                        path = features/f"fold{fold['fold']}_{role}.npz"
                        with np.load(path,allow_pickle=False) as arrays:
                            expected = fold[key]
                            if arrays["sample_ids"].tolist() != expected or arrays["features"].shape != (len(expected),2048) or not np.isfinite(arrays["features"]).all():
                                raise ValueError("Embeddings de fold/IDs incompatibles")
                        feature_files.append(str(path))
                with np.load(features/"train_full.npz",allow_pickle=False) as arrays:
                    if arrays["sample_ids"].tolist() != current["train_ids"] or arrays["features"].shape != (len(current["train_ids"]),2048):
                        raise ValueError("Embeddings completos incompatibles")
                feature_files.append(str(features/"train_full.npz"))
                inventory.update(features.glob("*.npz"))
                for fold in current["validation_folds"]:
                    image_manifest = json.loads((directory/f"images_fold{fold['fold']}.json").read_text())
                    for image in image_manifest["images"]:
                        if file_hash(image["path"]) != image["sha256"]:
                            raise ValueError("PNG de fold modificado")
                        inventory.add(Path(image["path"]))
            inventory.update(directory.glob("*"))
            inventory.add(Path(selection["config"]["protocol"]["split_path"]))
            inventory.add(Path(current["manifest_path"]))
            for model in selection["model_files"].values():
                if file_hash(model["path"]) != model["sha256"]:
                    raise ValueError("Modelo entrenado modificado")
                inventory.add(Path(model["path"]))
    test_metrics = json.loads((args.test/"test_metrics.json").read_text())
    with (args.test/"test_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["cohort"],row["method"])].append(row)
    if len(groups) != 8 or len(rows) != 960:
        raise ValueError("Test incompleto: se esperan ocho modelos ×120")
    for (cohort,method),predictions in groups.items():
        if {r["sample_id"] for r in predictions} != set(split["test_ids"]):
            raise ValueError("Test no corresponde al split")
        verify_metrics(predictions,test_metrics[cohort][method],by_id)
        metric_groups += 1
    # Comprueba límites aprendidos en train sin volver a predecir ni reajustar.
    for cohort,methods in design["cohorts"].items():
        for method,information in methods.items():
            if method!="resnet":
                continue
            selection = information["selection"]
            directory = Path(information["run_dir"])
            current = json.loads(Path(selection["config"]["protocol"]["split_path"]).read_text())
            for fold in current["validation_folds"]:
                metadata = json.loads((directory/f"representation_fold{fold['fold']}.json").read_text())
                expected_upper = max(by_id[sid]["signal_max"] for sid in fold["train_ids"])
                if metadata["y_bounds"] != [0.,expected_upper]:
                    raise ValueError("Límites de imagen no aprendidos exclusivamente en fit")
            expected_upper = max(by_id[sid]["signal_max"] for sid in current["train_ids"])
            if selection["y_bounds_full_train"] != [0.,expected_upper]:
                raise ValueError("Límites finales inconsistentes con train")
    snapshot_count = verify_historical_sources()
    for line in Path("requirements.lock.txt").read_text().splitlines():
        name,version = line.split("==",1)
        if importlib.metadata.version(name) != version:
            raise ValueError("Ambiente diferente del lock: "+name)
    result = subprocess.run([sys.executable,"-m","pip","check"],capture_output=True,text=True)
    if result.returncode:
        raise ValueError("pip check falló: "+result.stdout+result.stderr)
    report_artifacts = json.loads((args.report/"report_artifacts.json").read_text())
    report_artifacts["report_path"] = str(resolve_archived_path(report_artifacts["report_path"],report_artifacts["report_sha256"]))
    if file_hash(report_artifacts["report_path"]) != report_artifacts["report_sha256"]:
        raise ValueError("Reporte modificado")
    inventory.update(args.test.glob("*"))
    inventory.update(args.report.glob("*"))
    inventory.update(Path(report_artifacts["figures"]).glob("*"))
    inventory.update(args.design.parent.glob("*.json"))
    inventory.update(Path("configs").glob("sesion02_*.json"))
    inventory.update(Path(".").glob("requirements*.txt"))
    inventory.add(Path(report_artifacts["report_path"]))
    inventory.add(Path("artifacts/models/pretrained/resnet50-11ad3fa6.pth"))
    inventory.update((Path("data/features")/args.test.name).glob("*.npz"))
    hashes = {str(path):file_hash(path) for path in sorted(inventory) if path.is_file()}
    save_json(out/"artifact_hashes.json",hashes)
    save_json(out/"verification.json",{"success":True,"n_raw_verified":len(raw_verified),"n_metric_groups_independently_verified":metric_groups,
              "n_cv_groups":metric_groups-8,"n_test_models":8,"n_test_prediction_rows":len(rows),"n_feature_npz_verified":len(feature_files),
              "snapshot_files_verified":snapshot_count,"artifact_files_hashed":len(hashes),"lock_matches":True,
              "pip_check":result.stdout.strip(),"report_sha256":report_artifacts["report_sha256"],
              "test_predictions_recomputed":False,"no_test_tuning":True})
    print("Verificación:600 raw sin cambios;",metric_groups,"grupos de métricas coinciden con sklearn;",len(feature_files),"NPZ correctos;",
          snapshot_count,"archivos de snapshots íntegros;",len(hashes),"artefactos con hash; pip check OK",flush=True)


if __name__ == "__main__":
    main()
