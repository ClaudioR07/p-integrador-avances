"""Descargar SOLO pesos oficiales y comprobar entrada/embedding en train."""
from pathlib import Path
import argparse
import json
import time

from experiments.exp01_baseline_directo import load_protocol
from features.resnet50_extractor import ResNet50Extractor
from preprocessing.spectra import load_ids
from preprocessing.to_image import fit_y_bounds, render_png
from utils.provenance import new_run, save_json, file_hash
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/sesion02_principal.json"))
    args = parser.parse_args()
    config,split,records = load_protocol(args.config)
    out = new_run("resnet_probe",{"config":config,"config_sha256":file_hash(args.config)})
    import torch
    import torchvision
    import numpy as np
    from torchvision.models import ResNet50_Weights
    from PIL import Image
    import io
    set_seed(config["seed"],torch_enabled=True)
    torch.set_num_threads(config["resnet"]["num_threads"])
    weights = getattr(ResNet50_Weights,config["resnet"]["weights"])
    if not weights.url.startswith("https://download.pytorch.org/models/"):
        raise ValueError("Fuente de pesos no autorizada")
    checkpoint = Path(config["resnet"]["checkpoint_path"])
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    if not checkpoint.exists():
        print("Descarga autorizada de pesos oficiales:",weights.url,flush=True)
        torch.hub.download_url_to_file(weights.url,checkpoint,hash_prefix="11ad3fa6")
    extractor = ResNet50Extractor(config["resnet"])
    train = split["validation_folds"][0]["train_ids"]
    signals,labels = load_ids(records,train)
    bounds = fit_y_bounds(signals)
    chosen = [next(i for i,label in enumerate(labels) if label==k) for k in range(6)]
    pngs = [render_png(signals[i],bounds,config["image"]) for i in chosen]
    tensors = torch.stack([extractor.transform(Image.open(io.BytesIO(p)).convert("RGB")) for p in pngs])
    start = time.perf_counter()
    values = extractor.transform_pngs(pngs)
    seconds = time.perf_counter()-start
    if tensors.shape != (6,3,224,224) or not torch.isfinite(tensors).all() or not np.isfinite(values).all():
        raise ValueError("Entrada/embedding de prueba inválidos")
    save_json(out/"probe.json",{"weights_url":weights.url,"weights_sha256":extractor.weights_sha256,"checkpoint":str(checkpoint),
              "torch":torch.__version__,"torchvision":torchvision.__version__,"cuda_available":torch.cuda.is_available(),"device":"cpu",
              "transform":extractor.transform_description,"input_shape":list(tensors.shape),"input_range":[float(tensors.min()),float(tensors.max())],
              "embedding_shape":list(values.shape),"embedding_range":[float(values.min()),float(values.max())],"embedding_finite":bool(np.isfinite(values).all()),
              "trainable_parameters":sum(p.numel() for p in extractor.model.parameters() if p.requires_grad),"model_eval":not extractor.model.training,
              "y_bounds_fold0_train":bounds,"sample_ids":[train[i] for i in chosen],"seconds":seconds})
    print("Probe ResNet:",tensors.shape,"→",values.shape,"segundos",seconds,flush=True)


if __name__ == "__main__":
    main()
