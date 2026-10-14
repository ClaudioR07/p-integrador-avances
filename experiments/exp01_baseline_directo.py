"""SVM/RF sobre 2001 puntos. No evalúa el test reservado."""
from pathlib import Path
import argparse
import json

from datasets.splits import check_split, check_folds
from engine.cross_validation import compare_candidates
from models.classical import make_candidates
from preprocessing.spectra import load_ids
from utils.provenance import new_run, save_json, file_hash


def load_protocol(config_path):
    config = json.loads(Path(config_path).read_text())  # JSON es un subconjunto de YAML.
    split_path = Path(config["protocol"]["split_path"])
    if config["protocol"].get("split_sha256") and file_hash(split_path) != config["protocol"]["split_sha256"]:
        raise ValueError("Hash de split distinto de la configuración congelada")
    split = json.loads(split_path.read_text())
    if split["status"] != config["protocol"]["required_status"]:
        raise ValueError("Protocolo pendiente: validar conflictos de etiquetas y agrupación antes de entrenar")
    manifest_path = Path(split["manifest_path"])
    if file_hash(manifest_path) != split["manifest_sha256"]:
        raise ValueError("Hash de manifiesto distinto")
    records = json.loads(manifest_path.read_text())
    check_split(records,split)
    check_folds(records,split)
    return config,split,records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/config.yaml"))
    args = parser.parse_args()
    out = new_run("exp01", {"config_path":str(args.config),"config_sha256":file_hash(args.config)})
    config,split,records = load_protocol(args.config)
    from utils.seed import set_seed
    set_seed(config["seed"])
    import numpy as np
    import joblib
    from sklearn.base import clone
    ids = split["train_ids"]
    signals,labels = load_ids(records,ids)  # No se leen señales de test.
    x = np.asarray(signals,dtype=np.float64)
    candidates = make_candidates(config["baseline"],config["seed"])
    def representation(train_indices,val_indices,fold):
        return x[train_indices],x[val_indices],{"kind":"2001_puntos_originales","learned_preprocessing":"StandardScaler dentro de Pipeline SVM por fold; RF sin escalado"}
    summary = compare_candidates(candidates,ids,labels,split["validation_folds"],representation,out)
    # Congelar un ganador por familia mediante CV; ningún test se evalúa aquí.
    selected = {family:max((n for n in candidates if n.startswith(family)),key=lambda n:summary[n]["f1_macro"]["mean"])
                for family in ("svm","rf")}
    model_dir = Path("artifacts/models") / out.name
    model_dir.mkdir(parents=True,exist_ok=False)
    for name in selected.values():
        model = clone(candidates[name]).fit(x,labels)
        joblib.dump(model,model_dir / f"{name}.joblib")
    save_json(out / "selected.json",{"selected":selected,"selection_metric":"mean_fold_f1_macro","test_status":"no_evaluado",
                                     "config":config,"split_sha256":file_hash(config["protocol"]["split_path"]),
                                     "manifest_sha256":split["manifest_sha256"],"n_train":len(ids),"n_test_reserved":len(split["test_ids"]),
                                     "train_ids":ids,"model_files":{name:{"path":str(model_dir/f"{name}.joblib"),
                                     "sha256":file_hash(model_dir/f"{name}.joblib")} for name in selected.values()}})


if __name__ == "__main__":
    main()
