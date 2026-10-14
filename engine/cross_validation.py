"""Comparación mediante CV progresiva de grupos dentro de train."""
from pathlib import Path
import csv
import time
import statistics
import json

from evaluation.metrics import classification_metrics
from utils.provenance import save_json


def compare_candidates(candidates, ids, labels, folds, representation, out):
    import numpy as np
    from sklearn.base import clone
    index = {sid:i for i,sid in enumerate(ids)}
    results, predictions = {}, []
    for fold in folds:
        train_indices = [index[sid] for sid in fold["train_ids"]]
        val_indices = [index[sid] for sid in fold["validation_ids"]]
        x_train, x_val, metadata = representation(train_indices,val_indices,fold["fold"])
        save_json(out / f"representation_fold{fold['fold']}.json",metadata)
        y_train = np.asarray([labels[i] for i in train_indices])
        y_val = [labels[i] for i in val_indices]
        for name,candidate in candidates.items():
            model = clone(candidate)
            started = time.perf_counter()
            model.fit(x_train,y_train)
            fit_seconds = time.perf_counter()-started
            started = time.perf_counter()
            prediction = model.predict(x_val).tolist()
            infer_seconds = time.perf_counter()-started
            if hasattr(model,"decision_function"):
                scores = model.decision_function(x_val).tolist()
                score_kind = "decision_function_ovr_no_probabilidad"
            else:
                scores = model.predict_proba(x_val).tolist()
                score_kind = "predict_proba"
            metric = classification_metrics(y_val,prediction)
            metric.update({"fold":fold["fold"],"n_train":len(train_indices),"n_validation":len(val_indices),
                           "fit_seconds":fit_seconds,"inference_seconds":infer_seconds})
            results.setdefault(name,[]).append(metric)
            save_json(out / f"{name}_fold{fold['fold']}.json",metric)
            for sid,truth,pred,score in zip(fold["validation_ids"],y_val,prediction,scores):
                predictions.append({"candidate":name,"fold":fold["fold"],"sample_id":sid,"true_index":truth,"predicted_index":pred,
                                    "score_kind":score_kind,"score_class_indices":json.dumps(model.classes_.tolist()),"scores":json.dumps(score)})
            print(name, "fold",fold["fold"],"F1 macro",metric["f1_macro"],flush=True)
    summary = {}
    for name,metrics in results.items():
        summary[name] = {key:{"mean":statistics.mean(m[key] for m in metrics),
                              "std":statistics.stdev(m[key] for m in metrics)}
                         for key in ("accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro")}
        selected = [p for p in predictions if p["candidate"]==name]
        summary[name]["pooled_validation"] = classification_metrics([p["true_index"] for p in selected],[p["predicted_index"] for p in selected])
    with (out / "cv_predictions.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["candidate","fold","sample_id","true_index","predicted_index","score_kind","score_class_indices","scores"])
        writer.writeheader()
        writer.writerows(predictions)
    save_json(out / "cv_metrics.json",summary)
    return summary
