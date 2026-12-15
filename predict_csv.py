"""Clasificar un espectro CSV nuevo con el Random Forest congelado."""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from datasets.loader import CLASS_NAMES, read_spectrum, validate_spectrum


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / "artifacts/models/P013_20261013-171741/rf_depthNone.joblib"
MODEL_SHA256 = "4e79ae68b3db6fb845cdbab1b5eedfef89fc02f84701b1edb9c1806115d48895"
EXPECTED_FEATURES = 2001

ISSUE_MESSAGES = {
    "dimension_no_2001": "se esperaban exactamente 2001 puntos espectrales",
    "valores_no_finitos": "se encontraron valores no finitos (NaN o infinito)",
    "eje_no_estrictamente_creciente": "el eje de longitud de onda debe estar en orden estrictamente creciente",
    "longitudes_repetidas": "el eje contiene longitudes de onda repetidas",
    "rejilla_distinta_de_1450_1650_paso_0.1": "el eje debe cubrir 1450--1650 nm con paso de 0.1 nm",
    "metadatos_dimension_inconsistente": "el metadato Sampling Points no coincide con los puntos leídos",
    "metadatos_dimension_invalida": "el metadato Sampling Points no es numérico",
}


class CsvValidationError(ValueError):
    """El CSV no tiene la estructura espectral que requiere el modelo."""


@dataclass(frozen=True)
class Prediction:
    path: Path
    class_index: int
    class_name: str
    probabilities: dict[str, float]
    seconds: float


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Carga y comprueba el artefacto RF congelado, sin ajustarlo."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"No se encontró el modelo Random Forest: {model_path}")
    if model_path.resolve() == DEFAULT_MODEL_PATH.resolve() and _sha256(model_path) != MODEL_SHA256:
        raise RuntimeError("El hash del modelo no coincide con el artefacto congelado")
    model = joblib.load(model_path)
    if getattr(model, "n_features_in_", None) != EXPECTED_FEATURES:
        raise RuntimeError("El modelo no es compatible con 2001 valores espectrales")
    classes = list(getattr(model, "classes_", []))
    if classes != list(range(len(CLASS_NAMES))) or not hasattr(model, "predict_proba"):
        raise RuntimeError("El artefacto no contiene el Random Forest esperado de seis clases")
    return model


def read_external_spectrum(path: Path):
    """Lee un CSV externo con el parser del proyecto y explica sus errores."""
    try:
        spectrum = read_spectrum(Path(path), allow_external=True)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise CsvValidationError(f"No se pudo leer el CSV: {exc}") from exc
    issues = validate_spectrum(spectrum)
    if issues:
        details = "; ".join(ISSUE_MESSAGES.get(issue, issue) for issue in issues)
        raise CsvValidationError(f"El CSV no es compatible con el modelo: {details}.")
    return spectrum


def classify_csv(path: Path, model_path: Path = DEFAULT_MODEL_PATH) -> Prediction:
    """Clasifica un CSV válido sin escalado ni entrenamiento adicional."""
    started = perf_counter()
    spectrum = read_external_spectrum(path)
    model = load_model(model_path)
    features = np.asarray(spectrum.signal, dtype=np.float64).reshape(1, EXPECTED_FEATURES)
    class_index = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    by_class = {CLASS_NAMES[int(index)]: float(score)
                for index, score in zip(model.classes_, probabilities)}
    return Prediction(Path(path), class_index, CLASS_NAMES[class_index], by_class, perf_counter() - started)


def print_prediction(prediction: Prediction) -> None:
    print(f"Archivo analizado: {prediction.path.name}")
    print(f"Clase predicha: {prediction.class_name}")
    print("Probabilidades estimadas por Random Forest (no calibradas):")
    for name in CLASS_NAMES:
        print(f"  {name}: {prediction.probabilities[name]:.4f}")
    print(f"Tiempo de ejecución: {prediction.seconds:.3f} s")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clasificar un CSV espectral nuevo con el Random Forest congelado.")
    parser.add_argument("csv", type=Path, help="Ruta del CSV que se desea clasificar")
    args = parser.parse_args()
    try:
        print_prediction(classify_csv(args.csv))
    except (CsvValidationError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
