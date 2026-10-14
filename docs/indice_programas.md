# Índice de programas principales

| Nº | Entrada | Función |
|---|---|---|
| 001 | [Auditoría](programas/001_auditoria.py) | Leer y comprobar espectros, metadatos, rejillas y duplicados. |
| 002 | [Baseline](programas/002_baseline.py) | Entrenar y validar SVM/Random Forest sobre los 2001 puntos originales. |
| 003 | [ResNet-50](programas/003_resnet50.py) | Renderizar curvas, extraer características congeladas y comparar SVM/Random Forest. |

Los programas delegan en los módulos del proyecto. El número identifica el programa; cada ejecución conserva por separado configuración, versión Git, hashes, ambiente y resultados en artifacts/.

Para entregar una ejecución completa al asesor, [reproducir_avances.sh](../scripts/reproducir_avances.sh) encadena los programas 002 y 003, la congelación, evaluación y generación de tablas. Los auxiliares conservan sus nombres normales. Los hiperparámetros y requisitos están resumidos en [el reporte](../report/avances.md#hiperparámetros-y-reproducción-de-los-resultados).

El historial completo se conserva en el proyecto de trabajo. Esta entrega incluye únicamente código y referencias necesarias para la comparación presentada.
