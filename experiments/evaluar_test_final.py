"""Una apertura de test para el diseño congelado; ninguna selección ni fit."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import time

from datasets.splits import check_split, check_folds
from evaluation.metrics import classification_metrics
from preprocessing.spectra import load_ids
from preprocessing.to_image import render_png
from utils.provenance import new_run, save_json, file_hash
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design",type=Path,required=True)
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    if design["status"] != "congelado_antes_de_test":
        raise ValueError("Diseño no congelado")
    # Verificar todos los modelos y cohortes ANTES de abrir cualquier señal de test.
    protocols = {}
    for cohort,methods in design["cohorts"].items():
        for method,information in methods.items():
            if file_hash(information["selection_path"]) != information["selection_sha256"]:
                raise ValueError("Selección cambió después de congelar")
            selection = information["selection"]
            config = selection["config"]
            split_path = config["protocol"]["split_path"]
            if file_hash(split_path) != selection["split_sha256"]:
                raise ValueError("Split cambió después de congelar")
            split = json.loads(Path(split_path).read_text())
            if file_hash(split["manifest_path"]) != selection["manifest_sha256"]:
                raise ValueError("Manifiesto cambió después de congelar")
            records = json.loads(Path(split["manifest_path"]).read_text())
            check_split(records,split)
            check_folds(records,split)
            for model in selection["model_files"].values():
                if file_hash(model["path"]) != model["sha256"]:
                    raise ValueError("Modelo cambió después de congelar")
            protocols[cohort] = (split,records)
    ids = protocols["principal"][0]["test_ids"]
    if protocols["sensibilidad"][0]["test_ids"] != ids:
        raise ValueError("Cohortes con distinto test")
    receipt_path = args.design.parent/"test_access_receipt.json"
    if receipt_path.exists():
        raise ValueError("Este diseño ya abrió test: conservar recibo y resultados; no repetir silenciosamente")
    out = new_run("test",{"design_path":str(args.design),"design_sha256":file_hash(args.design)})
    with receipt_path.open("x") as f:
        json.dump({"opened_utc":datetime.now(timezone.utc).isoformat(),"design_sha256":file_hash(args.design),
                   "results_dir":str(out),"purpose":design.get("replication",{}).get("scope","Evaluación única de ocho modelos fijados por CV"),"test_ids":ids},f,indent=2)
    receipt_path.chmod(0o444)
    # Se abre test solo después de crear el recibo. No existe ningún fit en este programa.
    import numpy as np
    import joblib
    import torch
    from features.resnet50_extractor import ResNet50Extractor
    set_seed(20261013,torch_enabled=True)
    signals,truth = load_ids(protocols["principal"][1],ids)
    direct = np.asarray(signals,dtype=np.float64)
    results, predictions = {}, []
    for cohort,methods in design["cohorts"].items():
        results[cohort] = {}
        for method,information in methods.items():
            selection = information["selection"]
            config = selection["config"]
            if method=="directo":
                x = direct
                representation = {"kind":"2001_puntos_originales"}
            else:
                torch.set_num_threads(config["resnet"]["num_threads"])
                extractor = ResNet50Extractor(config["resnet"])
                if extractor.weights_sha256 != selection["weights_sha256"]:
                    raise ValueError("Pesos ResNet diferentes de entrenamiento")
                bounds = selection["y_bounds_full_train"]
                pngs = [render_png(signal,bounds,config["image"]) for signal in signals]
                image_dir = Path("data/images")/out.name/cohort
                image_dir.mkdir(parents=True,exist_ok=False)
                image_rows = []
                for sid,png in zip(ids,pngs):
                    path = image_dir/f"{sid}.png"
                    with path.open("xb") as f:
                        f.write(png)
                    image_rows.append({"sample_id":sid,"path":str(path),"sha256":file_hash(path)})
                x = extractor.transform_pngs(pngs)
                feature_dir = Path("data/features")/out.name
                feature_dir.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(feature_dir/f"{cohort}_test.npz",features=x,sample_ids=np.asarray(ids))
                representation = {"y_bounds_learned_train":bounds,"images":image_rows,"extraction":extractor.last_stats,
                                  "weights_sha256":extractor.weights_sha256,"transform":extractor.transform_description,
                                  "clipped_points":sum(v<bounds[0] or v>bounds[1] for signal in signals for v in signal)}
            save_json(out/f"representation_{cohort}_{method}.json",representation)
            for family,name in selection["selected"].items():
                model = joblib.load(selection["model_files"][name]["path"])
                if model.n_features_in_ != x.shape[1] or model.classes_.tolist() != list(range(6)):
                    raise ValueError("Modelo incompatible con dimensión u orden de clases")
                start = time.perf_counter()
                pred = model.predict(x).tolist()
                seconds = time.perf_counter()-start
                if hasattr(model,"decision_function"):
                    scores,kind = model.decision_function(x).tolist(),"decision_function_ovr_no_probabilidad"
                else:
                    scores,kind = model.predict_proba(x).tolist(),"predict_proba"
                key = f"{method}_{family}"
                metrics = classification_metrics(truth,pred)
                metrics.update({"candidate":name,"n_test":len(ids),"inference_seconds":seconds,
                                "scope":"replica_test_previamente_observado" if "replication" in design else "test_final",
                                "cohort":cohort,"model_sha256":selection["model_files"][name]["sha256"]})
                results[cohort][key] = metrics
                save_json(out/f"test_{cohort}_{key}.json",metrics)
                for sid,y,p,score in zip(ids,truth,pred,scores):
                    predictions.append({"cohort":cohort,"method":key,"candidate":name,"sample_id":sid,
                                        "true_index":y,"predicted_index":p,"scores":json.dumps(score),
                                        "score_kind":kind,"score_class_indices":json.dumps(model.classes_.tolist())})
                print(cohort,key,"test BA",metrics["balanced_accuracy"],"F1 macro",metrics["f1_macro"],flush=True)
    with (out/"test_predictions.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    save_json(out/"test_metrics.json",results)
    save_json(out/"test_completed.json",{"completed_utc":datetime.now(timezone.utc).isoformat(),
              "receipt_path":str(receipt_path),"design_sha256":file_hash(args.design),"n_test":len(ids),"n_models":len(predictions)//len(ids),
              "selection_after_test":False,"results_sha256":file_hash(out/"test_metrics.json")})


if __name__ == "__main__":
    main()
