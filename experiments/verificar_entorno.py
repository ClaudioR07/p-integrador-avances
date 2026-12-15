"""Registrar dependencias disponibles y gates del protocolo; sin instalar."""
from pathlib import Path
import importlib.util
import json

from utils.provenance import new_run, save_json


def main():
    out = new_run("entorno")
    available = {name:importlib.util.find_spec(name) is not None for name in ("numpy","scipy","sklearn","joblib","PIL","torch","torchvision","yaml")}
    config = json.loads(Path("configs/config.yaml").read_text())
    split = json.loads(Path(config["protocol"]["split_path"]).read_text())
    save_json(out / "readiness.json",{"available":available,"protocol_status":split["status"],
              "baseline_executed":False,"resnet_extraction_executed":False,
              "reason":"Protocolo pendiente de validación y dependencias sin instalar; no se ejecuta entrenamiento ni descarga"})
    print("Disponibilidad:",available)
    print("Protocolo:",split["status"],"; entrenamiento pendiente")


if __name__ == "__main__":
    main()
