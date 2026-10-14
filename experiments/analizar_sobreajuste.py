"""Diagnóstico de modelos guardados: predice solo train y lee CV/test existentes."""
from pathlib import Path
import argparse
import csv
import json

from datasets.splits import check_split, check_folds
from evaluation.metrics import classification_metrics
from preprocessing.spectra import load_ids
from utils.provenance import file_hash, new_run, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--replica-inputs", action="store_true",
                        help="Usar resultados nuevos congelados de una réplica, registrando sus hashes")
    parser.add_argument("--parameters-only", action="store_true",
                        help="Exportar parámetros efectivos sin cargar señales ni hacer predicciones")
    args = parser.parse_args()
    if args.inventory is None and not args.replica_inputs:
        parser.error("Indicar --inventory para resultados históricos o --replica-inputs para una réplica nueva")
    out = new_run("sobreajuste", {key: str(value) for key, value in vars(args).items()})
    inventory = json.loads(args.inventory.read_text()) if args.inventory else None
    sources = {str(args.inventory): file_hash(args.inventory)} if args.inventory else {}

    def checked(path, expected=None):
        path = Path(path)
        digest = file_hash(path)
        if (inventory is not None and digest != inventory.get(path.as_posix())) or (expected and digest != expected):
            raise ValueError(f"Entrada distinta del inventario verificado: {path}")
        sources[str(path)] = digest
        return path

    design = json.loads(checked(args.design).read_text())
    test = json.loads(checked(args.test / "test_metrics.json").read_text())
    execution = json.loads(checked(args.test / "execution.json").read_text())
    if execution["config"]["design_sha256"] != sources[str(args.design)]:
        raise ValueError("El test guardado no corresponde al diseño indicado")
    if args.replica_inputs:
        if "replication" not in design:
            raise ValueError("--replica-inputs requiere un diseño identificado como réplica")
        completed = json.loads(checked(args.test / "test_completed.json").read_text())
        if completed["design_sha256"] != sources[str(args.design)] or completed["results_sha256"] != sources[str(args.test / "test_metrics.json")]:
            raise ValueError("Resultados nuevos distintos del diseño congelado")

    import joblib

    if args.parameters_only:
        parameters = {}
        for cohort, methods in design["cohorts"].items():
            parameters[cohort] = {}
            for method, info in methods.items():
                selection = json.loads(checked(info["selection_path"], info["selection_sha256"]).read_text())
                models = {}
                for family, candidate in selection["selected"].items():
                    model_info = selection["model_files"][candidate]
                    model = joblib.load(checked(model_info["path"], model_info["sha256"]))
                    if test[cohort][f"{method}_{family}"]["model_sha256"] != model_info["sha256"]:
                        raise ValueError("Modelo distinto del evaluado en test")
                    classifier = model.named_steps["classifier"] if hasattr(model, "named_steps") else model
                    models[family] = {
                        "candidate": candidate, "model_path": model_info["path"],
                        "model_sha256": model_info["sha256"],
                        "classifier_parameters": classifier.get_params(deep=False),
                        "n_features_in": int(model.n_features_in_),
                        "class_indices": model.classes_.tolist(),
                    }
                    if hasattr(model, "named_steps"):
                        models[family]["scaler_parameters"] = model.named_steps["scale"].get_params(deep=False)
                        models[family]["gamma_full_train"] = float(classifier._gamma)
                parameters[cohort][method] = {
                    "config": selection["config"], "models": models,
                    "split_sha256": selection["split_sha256"],
                    "manifest_sha256": selection["manifest_sha256"],
                }
                if method == "resnet":
                    parameters[cohort][method]["extractor"] = json.loads(checked(Path(info["run_dir"]) / "extractor.json").read_text())
                    parameters[cohort][method]["y_bounds_full_train"] = selection["y_bounds_full_train"]
        save_json(out / "hiperparametros.json", {
            "class_order": design["class_order"], "parameters": parameters,
            "source_sha256": sources, "models_refitted": False,
            "predictions_recomputed": False, "raw_signals_loaded": False,
        })
        print("Parámetros efectivos de ocho modelos:", out / "hiperparametros.json", flush=True)
        return

    import numpy as np

    metrics, predictions = {}, []
    common_ids = None
    for method, info in design["cohorts"]["principal"].items():
        selection = json.loads(checked(info["selection_path"], info["selection_sha256"]).read_text())
        split = json.loads(checked(selection["config"]["protocol"]["split_path"], selection["split_sha256"]).read_text())
        records = json.loads(checked(split["manifest_path"], split["manifest_sha256"]).read_text())
        check_split(records, split)
        check_folds(records, split)
        ids = split["train_ids"]
        if selection["train_ids"] != ids or (common_ids is not None and ids != common_ids):
            raise ValueError("Los modelos no comparten los mismos IDs de entrenamiento")
        common_ids = ids
        by_id = {row["sample_id"]: row for row in records}
        labels = [by_id[sid]["class_index"] for sid in ids]
        if method == "directo":
            signals, raw_labels = load_ids(records, ids)
            if raw_labels != labels:
                raise ValueError("Etiquetas originales inconsistentes")
            x = np.asarray(signals, dtype=np.float64)
            for sid in ids:
                sources[by_id[sid]["path"]] = by_id[sid]["csv_sha256"]
        elif method == "resnet":
            feature_path = checked(Path("data/features") / Path(info["run_dir"]).name / "train_full.npz")
            with np.load(feature_path, allow_pickle=False) as arrays:
                if arrays["sample_ids"].tolist() != ids:
                    raise ValueError("Embeddings fuera de los IDs de entrenamiento")
                x = arrays["features"]
        else:
            raise ValueError(f"Representación no contemplada: {method}")
        dimension = 2001 if method == "directo" else selection["embedding_dimension_observed"]
        if x.shape != (len(ids), dimension) or not np.isfinite(x).all():
            raise ValueError("Dimensiones o finitud de entrada inválidas")
        cv = json.loads(checked(Path(info["run_dir"]) / "cv_metrics.json", info["cv_metrics_sha256"]).read_text())
        for family, candidate in selection["selected"].items():
            key = f"{method}_{family}"
            model_info = selection["model_files"][candidate]
            model = joblib.load(checked(model_info["path"], model_info["sha256"]))
            if test["principal"][key]["model_sha256"] != model_info["sha256"]:
                raise ValueError("El modelo del test guardado no coincide")
            predicted = model.predict(x).tolist()
            train_metrics = classification_metrics(labels, predicted)
            metrics[key] = {
                "candidate": candidate, "n_train": len(ids), "train": train_metrics,
                "cv_mean_std": {name: value for name, value in cv[candidate].items() if name != "pooled_validation"},
                "cv_folds": [json.loads(checked(Path(info["run_dir"]) / f"{candidate}_fold{fold['fold']}.json").read_text()) for fold in split["validation_folds"]],
                "test_saved": test["principal"][key],
            }
            predictions.extend({"method": key, "sample_id": sid, "true_index": truth, "predicted_index": pred}
                               for sid, truth, pred in zip(ids, labels, predicted))
            print(key, "F1 macro train/CV/test:", train_metrics["f1_macro"],
                  cv[candidate]["f1_macro"]["mean"], test["principal"][key]["f1_macro"], flush=True)

    with (out / "train_predictions.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "sample_id", "true_index", "predicted_index"])
        writer.writeheader()
        writer.writerows(predictions)
    save_json(out / "diagnostico.json", {
        "cohort": "principal", "class_order": design["class_order"],
        "models_refitted": False, "resnet_features_recomputed": False,
        "test_predictions_recomputed": False, "test_signals_loaded": False,
        "scope": "Diagnóstico descriptivo posterior a test; no selección ni cambio de modelos.",
        "limitation": "Train usa el ajuste final completo; CV usa modelos de folds con menos muestras. No son brechas pareadas por fold ni evidencia entre sesiones independientes.",
        "metrics": metrics, "source_sha256": sources,
        "train_predictions_sha256": file_hash(out / "train_predictions.csv"),
    })


if __name__ == "__main__":
    main()
