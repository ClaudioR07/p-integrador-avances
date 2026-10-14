# Avances reproducibles: clasificación de espectros de flexión

Proyecto Integrador de Reyes Núñez Claudio César con el Dr. Miguel Torres Cisneros.

## Leer los avances

- [Reporte científico, resultados e hiperparámetros](report/avances.md).
- [Bitácora científica](docs/bitacora.md).
- [Índice de programas](docs/indice_programas.md).

Se comparan SVM y Random Forest sobre 2001 puntos originales y características ResNet-50 congeladas. La semilla es 20261013; las configuraciones y particiones originales están incluidas. La separación es temporal y por grupos inferidos; no prueba independencia entre adquisiciones. El test ya observado se reutiliza solo para reproducir resultados.

## Ejecutar y reproducir

Entorno comprobado: Linux, CPU, Python 3.13.5. En Windows se requiere WSL/Linux para esta receta. Desde la raíz de esta entrega, colocar únicamente las seis carpetas originales siguientes en data/raw/IA/:

```text
Espectro 0mm/
Espectro 0.3mm/
Espectro 0.5mm/
Espectro 1mm/
Espectro 1.5mm/
Espectro 2mm/
```

Son 100 CSV por clase, 600 en total. Los CSV se leen sin modificarlos y sus hashes se contrastan con los manifiestos. Comparativas/ queda excluida. Los datos originales no se distribuyen en este repositorio; usar los originales entregados por el asesor.

Con Python 3.13 instalado:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock.txt
export PROJECT_PYTHON="$PWD/.venv/bin/python"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
bash scripts/reproducir_avances.sh
```

La entrada descarga pesos oficiales de ResNet-50 si faltan (aproximadamente 103 MB), genera las curvas y características, reentrena ambos métodos en ambas cohortes, selecciona por CV y repite el test conocido. No requiere modelos, imágenes ni embeddings previos.

Al terminar imprime la ubicación del reporte nuevo. Esa carpeta contiene comparison.json, tablas CSV, matrices, replicacion.json y enlaces técnicos a los parámetros efectivos y al diagnóstico de entrenamiento. Se conservan las referencias originales. replicacion.json contrasta 3584 predicciones CV y 960 de test; una diferencia se registra y hace terminar la comparación con error. No debe corregirse ajustando contra test.

## Verificar archivos y consultar resultados sin entrenar

```bash
sha256sum --check MANIFEST.sha256
export PROJECT_PYTHON="$PWD/.venv/bin/python"
bash scripts/run_registered.sh experiments/reportar_comparacion.py --design artifacts/results/P020_20261013-172533/design.json --test artifacts/results/P022_20261013-172601 --preserve-report
```

El segundo comando regenera tablas y figuras desde métricas guardadas, sin entrenamiento ni inferencia nueva. El reporte científico también enlaza las predicciones de entrenamiento y los hiperparámetros originales ya calculados. Los programas numerados llaman a módulos auxiliares incluidos.

La entrega contiene código y referencias congeladas, no el entorno, datos, cachés ni el historial completo del proyecto. La versión y hashes están en entrega.json y MANIFEST.sha256. Los resultados no demuestran mayor sensibilidad física del instrumento; las unidades y la estructura de adquisición siguen pendientes.

**Comprobación de esta entrega:** [verificación desde una copia limpia](artifacts/results/AUX_verificar_entrega_20261014-124331-522577/validation.json). Se usó el entorno CPU local y una caché de embeddings inicialmente vacía; no representa otro equipo ni otra adquisición.
