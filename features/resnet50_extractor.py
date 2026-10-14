"""ResNet-50 congelada; los pesos deben existir localmente, sin descargas implícitas."""
from pathlib import Path
import hashlib
import io
import json
import time


class ResNet50Extractor:
    def __init__(self, config):
        import torch
        from torchvision.models import resnet50, ResNet50_Weights
        self.torch = torch
        self.config = config
        self.device = torch.device(config["device"])
        weights = getattr(ResNet50_Weights, config["weights"])
        checkpoint = Path(config.get("checkpoint_path",Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/",1)[-1]))
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Pesos ausentes: {checkpoint}. Descargar solo con autorización explícita.")
        self.weights_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        expected_prefix = checkpoint.stem.rsplit("-",1)[-1]
        if not self.weights_sha256.startswith(expected_prefix):
            raise ValueError("Hash de pesos no coincide con el prefijo oficial")
        network = resnet50(weights=None)
        network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model = torch.nn.Sequential(*list(network.children())[:-1]).to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.transform = weights.transforms()
        self.transform_description = str(self.transform)
        import torchvision
        fingerprint = {"weights_sha256":self.weights_sha256,"transform":self.transform_description,
                       "torch":torch.__version__,"torchvision":torchvision.__version__,"device":str(self.device),
                       "dtype":"float32","threads":torch.get_num_threads()}
        self.cache_namespace = hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
        self.last_stats = {}

    def _infer(self, pngs):
        import numpy as np
        from PIL import Image
        batch_size = self.config["batch_size"]
        outputs = []
        with self.torch.inference_mode():
            for start in range(0,len(pngs),batch_size):
                tensors = [self.transform(Image.open(io.BytesIO(p)).convert("RGB")) for p in pngs[start:start+batch_size]]
                vectors = self.model(self.torch.stack(tensors).to(self.device)).flatten(1)
                if vectors.shape[1] != self.config["expected_embedding_dimension"]:
                    raise ValueError(f"Dimensión observada: {vectors.shape}")
                outputs.append(vectors.cpu().numpy())
        return np.concatenate(outputs)

    def transform_pngs(self, pngs):
        import numpy as np
        started = time.perf_counter()
        directory = Path(self.config.get("cache_dir","data/features/resnet_cache"))/self.cache_namespace
        directory.mkdir(parents=True,exist_ok=True)
        keys = [hashlib.sha256(p).hexdigest() for p in pngs]
        new = {key:png for key,png in zip(keys,pngs) if not (directory/f"{key}.npy").exists()}
        items = list(new.items())
        step = self.config["batch_size"]
        for start in range(0,len(items),step):
            batch = items[start:start+step]
            values = self._infer([png for key,png in batch])
            for (key,png),vector in zip(batch,values):
                if not np.isfinite(vector).all() or vector.shape != (self.config["expected_embedding_dimension"],):
                    raise ValueError("Embedding no finito o dimensión incorrecta")
                with (directory/f"{key}.npy").open("xb") as f:
                    np.save(f,vector,allow_pickle=False)
            print(f"ResNet: {min(start+step,len(items))}/{len(items)} PNG nuevos",flush=True)
        outputs = np.stack([np.load(directory/f"{key}.npy",allow_pickle=False) for key in keys])
        if not np.isfinite(outputs).all() or outputs.shape != (len(pngs),self.config["expected_embedding_dimension"]):
            raise ValueError("Cache incompatible o corrupta")
        self.last_stats = {"n_requested":len(keys),"n_unique":len(set(keys)),"n_new":len(items),
                           "seconds":time.perf_counter()-started,"cache_namespace":self.cache_namespace}
        return outputs
