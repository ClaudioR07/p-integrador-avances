# Clasificación de estados de flexión con espectros ópticos

Proyecto Integrador de Reyes Núñez Claudio César con el Dr. Miguel Torres Cisneros. Las instrucciones permanentes están en [CLAUDE.md](CLAUDE.md).

## Para revisar los avances

- [Primer avance](report/primer_avance.tex) y [segundo avance](report/segundo_avance.tex), con tablas y figuras.
- [Bitácora científica breve](docs/bitacora.md).
- [Índice de los tres programas principales](docs/indice_programas.md).

Se compararon señales originales y ResNet-50 congelada con SVM/Random Forest. En la cohorte principal, el SVM directo obtuvo balanced accuracy de 95.83 % en test; RF directo, 93.33 %. La representación ResNet inicial alcanzó 41.67 % y 50.83 %, respectivamente. Los resultados evalúan transferencia temporal provisional; no demuestran mayor sensibilidad física ni generalización a otro montaje.

Se controló la fuga de información mediante grupos, preprocesamiento dentro de cada fold y test reservado. Esto no garantiza ausencia de sobreajuste: ResNet muestra una brecha grande entre entrenamiento y validación/test; los modelos directos requieren comprobar estabilidad en nuevas adquisiciones.

## Ejecutar y reproducir

### Clasificar un CSV nuevo

Requisitos: [uv](https://docs.astral.sh/uv/getting-started/installation/), Python 3.13.5 y el modelo `artifacts/models/P013_20261013-171741/rf_depthNone.joblib`. Si uv no está instalado, usa el instalador oficial:

```sh
# Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
# Windows PowerShell
irm https://astral.sh/uv/install.ps1 | iex
```

Desde la raíz del proyecto, crea un entorno con Python 3.13.5 e instala las dependencias mínimas de inferencia. NumPy proporciona los arreglos numéricos, joblib carga el modelo serializado y scikit-learn contiene el clasificador. uv instala también las dependencias transitivas requeridas.

Si Python 3.13.5 no está instalado, ejecuta `uv python install 3.13.5` antes de crear el entorno.

El repositorio incluye `examples/espectro_sintetico.csv`, con 2001 pares sobre el eje de 1450 a 1650 nm. Para comprobar la instalación:

```bash
.venv/bin/python predict_csv.py examples/espectro_sintetico.csv
```

En Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe predict_csv.py examples/espectro_sintetico.csv
```

Este archivo es un ejemplo sintético para verificar el funcionamiento técnico. No representa una medición física real y no permite evaluar la precisión del modelo.

**Linux**:

```bash
uv venv --python 3.13.5 .venv
uv pip install --python .venv/bin/python "numpy==2.5.4" "joblib==1.6.0" "scikit-learn==1.9.1"
.venv/bin/python predict_csv.py "/ruta/al/archivo.csv"
```

**Windows PowerShell**:

```powershell
uv venv --python 3.13.5 .venv
uv pip install --python .venv\Scripts\python.exe "numpy==2.5.4" "joblib==1.6.0" "scikit-learn==1.9.1"
.\.venv\Scripts\python.exe predict_csv.py "C:\ruta\al\archivo.csv"
```

El programa carga el modelo congelado indicado arriba; no entrena ni modifica el modelo. El CSV puede estar fuera de las carpetas originales y de la raíz del proyecto, pero debe conservar el formato del analizador: metadatos opcionales seguidos por 2001 pares numéricos de longitud de onda y señal, desde 1450 hasta 1650 nm, en orden creciente y con paso de 0.1 nm. Si el formato no es compatible, la terminal explica el motivo y no produce una predicción.

Los CSV originales del proyecto no están incluidos en este repositorio. Para clasificar una medición, proporciona un archivo CSV externo compatible con el formato descrito arriba.

La salida muestra la clase predicha y las probabilidades estimadas por Random Forest para las etiquetas `0`, `0.3`, `0.5`, `1`, `1.5` y `2`. Esas probabilidades no están calibradas y las etiquetas conservan unidades físicas pendientes de confirmación. Esta inferencia clasifica un espectro; no demuestra una mejora de sensibilidad física del sensor.

### Alcance de esta entrega

La instalación anterior cubre la inferencia Random Forest. Para reproducir los experimentos completos se requieren además `requirements.lock.txt`, los datos originales autorizados, los pesos oficiales de ResNet-50 y los artefactos de referencia. La suite completa no pasa en el entorno mínimo: `test_autonomous_protocol` necesita un split histórico P003 no incluido y `test_resnet` requiere PyTorch, que no forma parte de las dependencias mínimas.

El repositorio incluye el modelo Random Forest requerido para inferencia y un CSV sintético de demostración. No incluye mediciones originales, otros modelos, pesos de ResNet, cachés ni resultados intermedios. Los reportes contienen las tablas y figuras experimentales presentadas; reproducir los experimentos completos requiere los datos originales y los pesos oficiales de ResNet-50 por separado.
