"""Metodología 4.1: preparar imágenes o CV con ResNet-50 local congelada."""
from pathlib import Path
import argparse
import hashlib
import json
import time

from engine.cross_validation import compare_candidates
from experiments.exp01_baseline_directo import load_protocol
from models.classical import make_candidates
from preprocessing.spectra import load_ids
from preprocessing.to_image import fit_y_bounds, render_png, write_png
from utils.provenance import new_run, save_json, file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/config.yaml"))
    parser.add_argument("--prepare-images",action="store_true")
    args = parser.parse_args()
    out = new_run("exp02",{"config_path":str(args.config),"config_sha256":file_hash(args.config),"prepare_images":args.prepare_images})
    if args.prepare_images:
        config = json.loads(args.config.read_text())
        split = json.loads(Path(config["protocol"]["split_path"]).read_text())
        if file_hash(split["manifest_path"]) != split["manifest_sha256"]:
            raise ValueError("Manifiesto modificado")
        records = json.loads(Path(split["manifest_path"]).read_text())
        from datasets.splits import check_split
        check_split(records,split)
    else:
        config,split,records = load_protocol(args.config)
    ids = split["train_ids"]
    signals,labels = load_ids(records,ids)
    if args.prepare_images:
        bounds = fit_y_bounds(signals)
        images = Path("data/images") / out.name / "preview_train"
        rows = []
        for sid,signal in zip(ids,signals):
            path = images / f"{sid}.png"
            write_png(path,signal,bounds,config["image"])
            rows.append({"sample_id":sid,"path":str(path),"sha256":file_hash(path),
                         "clipped_points":sum(v<bounds[0] or v>bounds[1] for v in signal)})
        save_json(out / "images_manifest.json",{"images":rows,"y_bounds":bounds,"image_config":config["image"],
                  "split_sha256":file_hash(config["protocol"]["split_path"]),"split_status":split["status"],
                  "usage":"Preparación de representación. No usar estas imágenes para CV: regenerar límites con train de cada fold.",
                  "test_status":"no_leido_para_imagenes","n_images":len(rows)})
        print("Imágenes derivadas de train:",len(rows),images,"Límites Y:",bounds)
        return
    import numpy as np
    import joblib
    from utils.seed import set_seed
    set_seed(config["seed"],torch_enabled=True)
    import torch
    torch.set_num_threads(config["resnet"].get("num_threads",2))
    from sklearn.base import clone
    from features.resnet50_extractor import ResNet50Extractor
    extractor = ResNet50Extractor(config["resnet"])
    save_json(out/"extractor.json",{"weights_sha256":extractor.weights_sha256,"transform":extractor.transform_description,
              "cache_namespace":extractor.cache_namespace,"cuda_available":torch.cuda.is_available(),"device":str(extractor.device),
              "torch_threads":torch.get_num_threads(),"parameters_trainable":sum(p.numel() for p in extractor.model.parameters() if p.requires_grad),
              "eval_mode":not extractor.model.training})
    feature_dir = Path("data/features") / out.name
    feature_dir.mkdir(parents=True,exist_ok=False)
    def representation(train_indices,val_indices,fold):
        started = time.perf_counter()
        bounds = fit_y_bounds([signals[i] for i in train_indices])
        arrays, stats, image_rows = [], [], []
        image_dir = Path("data/images")/out.name/f"fold{fold}"
        image_dir.mkdir(parents=True,exist_ok=False)
        for name,indices in (("train",train_indices),("validation",val_indices)):
            pngs = [render_png(signals[i],bounds,config["image"]) for i in indices]
            for i,png in zip(indices,pngs):
                path = image_dir/f"{ids[i]}.png"
                with path.open("xb") as f:
                    f.write(png)
                image_rows.append({"sample_id":ids[i],"role":name,"path":str(path),"sha256":file_hash(path)})
            embeddings = extractor.transform_pngs(pngs)
            stats.append(dict(extractor.last_stats,role=name))
            np.savez_compressed(feature_dir / f"fold{fold}_{name}.npz", features=embeddings,sample_ids=np.asarray([ids[i] for i in indices]))
            arrays.append(embeddings)
        save_json(out/f"images_fold{fold}.json",{"y_bounds":bounds,"images":image_rows,"image_config":config["image"]})
        return *arrays, {"y_bounds":bounds,"weights":config["resnet"]["weights"],"weights_sha256":extractor.weights_sha256,
                         "embedding_dimension":int(arrays[0].shape[1]),"image_config":config["image"],
                         "transform":extractor.transform_description,"extraction":stats,"representation_seconds":time.perf_counter()-started,
                         "clipped_validation_points":sum(v>bounds[1] for i in val_indices for v in signals[i])}
    candidates = make_candidates(config["baseline"],config["seed"])
    summary = compare_candidates(candidates,ids,labels,split["validation_folds"],representation,out)
    selected = {family:max((n for n in candidates if n.startswith(family)),key=lambda n:summary[n]["f1_macro"]["mean"])
                for family in ("svm","rf")}
    bounds = fit_y_bounds(signals)
    full_pngs = [render_png(s,bounds,config["image"]) for s in signals]
    full_images = Path("data/images")/out.name/"train_full"
    full_images.mkdir(parents=True,exist_ok=False)
    for sid,png in zip(ids,full_pngs):
        with (full_images/f"{sid}.png").open("xb") as f:
            f.write(png)
    full_features = extractor.transform_pngs(full_pngs)
    np.savez_compressed(feature_dir / "train_full.npz",features=full_features,sample_ids=np.asarray(ids))
    model_dir = Path("artifacts/models") / out.name
    model_dir.mkdir(parents=True,exist_ok=False)
    for name in selected.values():
        joblib.dump(clone(candidates[name]).fit(full_features,labels), model_dir / f"{name}.joblib")
    save_json(out / "selected.json",{"selected":selected,"test_status":"no_evaluado","y_bounds_full_train":bounds,
                                     "config":config,"weights_sha256":extractor.weights_sha256,"embedding_dimension_observed":full_features.shape[1],
                                     "split_sha256":file_hash(config["protocol"]["split_path"]),"manifest_sha256":split["manifest_sha256"],
                                     "train_ids":ids,"full_train_extraction":extractor.last_stats,
                                     "model_files":{name:{"path":str(model_dir/f"{name}.joblib"),"sha256":file_hash(model_dir/f"{name}.joblib")}
                                                    for name in selected.values()}})


if __name__ == "__main__":
    main()
