"""Lectura y validación de espectros CSV del analizador óptico."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import math

CLASS_NAMES = ["0", "0.3", "0.5", "1", "1.5", "2"]
CLASS_VALUES = [0.0, 0.3, 0.5, 1.0, 1.5, 2.0]
CLASS_DIRS = [f"Espectro {name}mm" for name in CLASS_NAMES]


@dataclass
class Spectrum:
    path: Path
    sha256: str
    wavelength: list[float]
    signal: list[float]
    metadata: dict


def allowed_files(root=Path("data/raw/IA")):
    root = Path(root)
    for label, folder in enumerate(CLASS_DIRS):
        directory = root / folder
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.glob("*.csv")):
            if path.is_symlink() or path.resolve().parent != directory.resolve():
                raise ValueError(f"Ruta no autorizada: {path}")
            yield label, path


def read_spectrum(path, *, allow_external=False):
    """Lee un espectro sin modificarlo.

    El comportamiento predeterminado conserva la restricción del pipeline de
    entrenamiento: solo acepta archivos dentro de las seis carpetas autorizadas.
    ``allow_external=True`` se reserva para inferencia sobre un CSV nuevo; la
    misma validación numérica se aplica después de leerlo.
    """
    path = Path(path)
    if not allow_external and (path.parent.name not in CLASS_DIRS or path.is_symlink()):
        raise ValueError(f"CSV fuera de las seis carpetas autorizadas: {path}")
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    wavelength, signal, metadata = [], [], {}
    started = False
    for line, row in enumerate(csv.reader(text.splitlines()), 1):
        if not row or not any(cell.strip() for cell in row):
            continue
        try:
            x = float(row[0])
        except ValueError:
            if started:
                raise ValueError(f"Fila no numérica después de la señal, línea {line}")
            metadata.setdefault(row[0].strip(), []).append(row[1:])
            continue
        if len(row) < 2 or any(cell.strip() for cell in row[2:]):
            raise ValueError(f"Par numérico mal formado, línea {line}")
        try:
            y = float(row[1])
        except ValueError as exc:
            raise ValueError(f"Señal inválida, línea {line}") from exc
        started = True
        wavelength.append(x)
        signal.append(y)
    if not wavelength:
        raise ValueError("CSV sin pares numéricos")
    return Spectrum(path, hashlib.sha256(raw).hexdigest(), wavelength, signal, metadata)


def validate_spectrum(spectrum):
    x, y = spectrum.wavelength, spectrum.signal
    issues = []
    if len(x) != 2001:
        issues.append("dimension_no_2001")
    if not all(math.isfinite(v) for v in x + y):
        issues.append("valores_no_finitos")
    if any(b <= a for a, b in zip(x, x[1:])):
        issues.append("eje_no_estrictamente_creciente")
    if len(set(x)) != len(x):
        issues.append("longitudes_repetidas")
    if len(x) == 2001 and any(abs(v - (1450 + i * .1)) > 1e-8 for i, v in enumerate(x)):
        issues.append("rejilla_distinta_de_1450_1650_paso_0.1")
    declared = spectrum.metadata.get("Sampling Points", [[""]])[0][0]
    if declared:
        try:
            if float(declared) != len(x):
                issues.append("metadatos_dimension_inconsistente")
        except ValueError:
            issues.append("metadatos_dimension_invalida")
    return issues
