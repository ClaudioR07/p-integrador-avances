# Avances científicos: clasificación de espectros de flexión

**Proyecto Integrador — Reyes Núñez Claudio César · Dr. Miguel Torres Cisneros**

## Pregunta y protocolo

Se compararon SVM y Random Forest sobre señales originales de 2001 puntos y sobre características ResNet-50 extraídas de curvas renderizadas. Son seis condiciones etiquetadas 0, 0.3, 0.5, 1, 1.5 y 2; las unidades físicas siguen pendientes.

El análisis principal conserva 600 registros y etiquetas: 480 entrenamiento y 120 prueba, 80/20 por clase. Se mantienen juntos ciclos inferidos, timestamps coincidentes y señales idénticas. Cinco folds progresivos por grupos seleccionan candidatos exclusivamente dentro de train; 228 muestras únicas se usan en validación. La evaluación original de test se realizó una vez al final, después de congelar el diseño. Su repetición para comprobar reproducibilidad se identifica por separado; no aporta un nuevo test independiente.

## Comparación principal

| Método | F1 macro CV, media ± DE | Balanced accuracy test | F1 macro test |
|---|---:|---:|---:|
| SVM directo | 0.8388 ± 0.1488 | 95.83 % | 0.9580 |
| RF directo | 0.8995 ± 0.0888 | 93.33 % | 0.9325 |
| ResNet + SVM | 0.3401 ± 0.0890 | 41.67 % | 0.4008 |
| ResNet + RF | 0.3886 ± 0.0454 | 50.83 % | 0.5049 |

Random Forest fue mejor en CV; SVM obtuvo el mayor resultado del bloque final. La desviación entre folds es descriptiva, no un intervalo de confianza. En este test balanceado, accuracy y balanced accuracy coinciden.

![Comparación de F1 en validación y test](../artifacts/figures/P024_20261013-172940/comparacion_f1.png)

## Hiperparámetros y reproducción de los resultados

El requisito del asesor es que el código entregado permita repetir el procedimiento y obtener las métricas presentadas. Se deben conservar juntos **código y módulos auxiliares, datos originales válidos, particiones congeladas, configuraciones, pesos oficiales y versiones de bibliotecas**.

| Componente | Configuración utilizada |
|---|---|
| SVM, directo y ResNet | Kernel RBF, `C=10`, `gamma='scale'`, tolerancia `0.001`, sin ponderación de clases; `StandardScaler` con centrado y escalado dentro de cada fold. |
| Random Forest, directo y ResNet | 200 árboles, `max_depth=None` (sin límite impuesto), criterio Gini, `max_features='sqrt'`, `min_samples_split=2`, `min_samples_leaf=1`, `bootstrap=True`, `n_jobs=1`, sin ponderación de clases. |
| ResNet-50 | Pesos `IMAGENET1K_V2`, extractor congelado en evaluación, 2048 características, CPU, lotes de 16 y dos hilos. No se entrenó la red. |
| Representación de curvas | RGB 224×224, curva negra de un píxel sobre blanco, margen de ocho píxeles, escala lineal, sin texto; eje Y desde cero hasta el máximo de entrenamiento de cada fold. Normalización oficial de los pesos de ResNet. |

**Selección y semilla.** Se compararon `C ∈ {1, 10}` y profundidades RF `{None, 20}`. Ganó el mayor F1 macro medio de cinco folds; ante empate se conservó el primer candidato. Los ocho modelos seleccionaron `C=10` o profundidad `None`. La semilla fue **20261013**. `gamma='scale'` se calcula sobre las entradas de entrenamiento ya escaladas, no sobre test ([definición de SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)). Todos los parámetros efectivos, incluidos los valores por defecto, están en el [registro de hiperparámetros](../artifacts/results/AUX_analizar_sobreajuste_20261013-184847-520536/hiperparametros.json).

**Ejecución completa.** Con el entorno y archivos indicados en el [README](../README.md#ejecutar-y-reproducir), ejecutar `bash scripts/reproducir_avances.sh`. La entrada repite ambos experimentos y cohortes, selecciona por CV, congela el diseño, evalúa el test conocido y genera tablas, matrices y un reporte nuevo. Conserva los resultados anteriores. Requiere los 600 CSV de las seis clases; `Comparativas/` permanece excluida. Si faltan pesos de ResNet, descarga únicamente los oficiales.

La reproducción debe distinguirse de regenerar tablas desde métricas guardadas, que no vuelve a entrenar. El entorno de referencia es Linux/CPU con Python 3.13.5 y las versiones de [requirements.lock.txt](../requirements.lock.txt). La coincidencia en otro equipo se debe comprobar mediante métricas y predicciones; cambiar plataforma o versiones puede alterar los resultados ([alcance de reproducibilidad de PyTorch](https://docs.pytorch.org/docs/2.14/notes/randomness.html)).

**Comprobación obtenida.** Se reentrenaron los ocho clasificadores con las configuraciones congeladas. Coincidieron las **3584 predicciones de CV y las 960 de test** con la referencia, incluidas ambas cohortes; las métricas coincidieron con tolerancia absoluta de `1e-12`. Se regeneraron las curvas desde CSV y ResNet reutilizó su caché identificada por pesos y transformación. Esta comprobación local no acredita reproducción en otro equipo ni independencia experimental. Evidencia: [verificación de la réplica](../artifacts/results/AUX_reportar_comparacion_20261013-185351-958544/replicacion.json) y [tablas reproducidas](../artifacts/results/AUX_reportar_comparacion_20261013-185351-958544/comparison.json).

**Entrega comprobada desde una copia limpia, 14 de octubre.** Se ejecutó únicamente el código exportado, sin imágenes, modelos ni caché de embeddings previos. Con los originales disponibles como lectura y pesos oficiales suministrados localmente, se reentrenaron ocho modelos. Coincidieron las 3584 predicciones de CV, 960 de test, 1920 de entrenamiento y los hiperparámetros de referencia. La entrega también se comprobó sin el archivo de instrucciones del agente. Se usó el mismo entorno CPU bloqueado; no se comprobó una instalación en otro equipo. La [verificación de entrega](../artifacts/results/AUX_verificar_entrega_20261014-124331-522577/validation.json) conserva hashes y resultados. El programa también genera ahora las tablas de entrenamiento y los hiperparámetros, además de CV/test.

## Diagnóstico de sobreajuste

**Un resultado alto en test no demuestra ausencia de sobreajuste.** Se aplicaron cuatro controles para reducir fuga de información y optimismo en la evaluación:

- Separación por grupos y tiempo: las señales idénticas y los grupos inferidos permanecen juntos en train/test y en los folds.
- Selección de hiperparámetros mediante cinco folds progresivos, exclusivamente dentro de entrenamiento.
- Escalado del SVM y límites de las imágenes aprendidos solo con entrenamiento de cada fold.
- Diseño congelado antes de evaluar conjuntamente los modelos en el test final.

Para comprobar la brecha, se calcularon predicciones de los cuatro modelos principales guardados sobre sus 480 muestras de entrenamiento. Se reutilizaron las métricas registradas de CV y test; este diagnóstico posterior no reajustó modelos ni volvió a predecir el test. La réplica completa descrita arriba es una ejecución posterior y separada.

| Método | F1 macro entrenamiento | F1 macro CV, media | F1 macro test |
|---|---:|---:|---:|
| SVM directo | 0.9814 | 0.8388 | 0.9580 |
| RF directo | 0.9814 | 0.8995 | 0.9325 |
| ResNet + SVM | 0.9814 | 0.3401 | 0.4008 |
| ResNet + RF | 0.9812 | 0.3886 | 0.5049 |

El entrenamiento corresponde al ajuste final completo; CV promedia modelos ajustados con subconjuntos menores. La comparación es descriptiva y no constituye una brecha pareada por fold.

**Interpretación.** Los modelos directos presentan evidencia favorable de generalización dentro de esta adquisición, pero el SVM cayó hasta F1 0.5841 en un fold temporal. ResNet presenta una brecha grande compatible con sobreajuste y dificultades de generalización; congelar el extractor no impide que sus clasificadores memoricen características. La deriva temporal también podría contribuir. Los grupos inferidos no prueban independencia entre sesiones.

**Comprobación pendiente.** Medir entrenamiento y validación del mismo modelo por fold, construir curvas de aprendizaje y estudiar mayor regularización exclusivamente con CV. La validación entre nuevas adquisiciones será necesaria. Esta interpretación sigue el diagnóstico mediante [curvas de entrenamiento y validación de scikit-learn](https://scikit-learn.org/stable/modules/learning_curve.html).

[Métricas, controles y hashes del diagnóstico](../artifacts/results/AUX_analizar_sobreajuste_20261013-182354-421351/diagnostico.json) · [Predicciones de entrenamiento](../artifacts/results/AUX_analizar_sobreajuste_20261013-182354-421351/train_predictions.csv) · [Comando y versión del código](../artifacts/results/AUX_analizar_sobreajuste_20261013-182354-421351/registration.json).

## Errores relevantes

SVM directo cometió cinco errores: cuatro 0.5→0.3 y uno 0.3→0. No hubo errores 0.3→0.5. Las clases críticas siguen mereciendo atención aunque el resultado global sea alto.

| Clase | Precision SVM directo | Recall SVM directo | F1 SVM directo |
|---|---:|---:|---:|
| 0 | 0.9524 | 1.0000 | 0.9756 |
| 0.3 | 0.8261 | 0.9500 | 0.8837 |
| 0.5 | 1.0000 | 0.8000 | 0.8889 |
| 1 | 1.0000 | 1.0000 | 1.0000 |
| 1.5 | 1.0000 | 1.0000 | 1.0000 |
| 2 | 1.0000 | 1.0000 | 1.0000 |

![Matriz de confusión del SVM directo](../artifacts/figures/P024_20261013-172940/test_principal_directo_svm_counts.png)

## Sensibilidad a las etiquetas contradictorias

Se detectaron siete grupos de señales idénticas con distintas etiquetas, 16 archivos. El principal los conserva. La sensibilidad excluyó únicamente esos registros de train, antes de observar test: 584 registros, 464 train y el mismo test de 120. No se cambió ningún original ni se seleccionó retrospectivamente la cohorte más favorable.

| Método | Balanced accuracy test, principal | Balanced accuracy test, sensibilidad |
|---|---:|---:|
| SVM directo | 95.83 % | 95.83 % |
| RF directo | 93.33 % | 94.17 % |
| ResNet + SVM | 41.67 % | 43.33 % |
| ResNet + RF | 50.83 % | 46.67 % |

## Alcance y conclusiones

Los vectores directos superaron a esta representación ResNet en CV y test. Se probaron C=1 y 10 para SVM y profundidades None/20 para RF con 200 árboles; se seleccionaron C=10 y profundidad None. Las imágenes eran RGB 224×224, curvas negras sin texto y límites ajustados solo en train. ResNet permaneció congelada, con 2048 características observadas. Todas las variantes conservan sus registros técnicos.

La separación temporal y los 67 grupos inferidos no acreditan independencia entre montajes. Hay variación importante entre tramos de CV. La compresión de 2001 puntos en una imagen y el dominio ImageNet son explicaciones posibles del menor rendimiento de ResNet, no causas demostradas. Clasificar bien no demuestra aumento de sensibilidad física ni resolución instrumental.

## Siguiente paso y preguntas al asesor

Priorizar una nueva adquisición intercalada, con identificadores de sesión, montaje y ciclo. Estudiar compresión/representaciones o regiones espectrales con CV agrupada; el test actual está cerrado para decisiones nuevas. Confirmar unidades mm/cm, definición de la señal y operación de Trace Type=Calculate, formato de fecha y origen de las señales idénticas con distintas etiquetas.

## Evidencia disponible

[Tablas y métricas completas](../artifacts/results/P024_20261013-172940/comparison.json), [predicciones de test](../artifacts/results/P022_20261013-172601/test_predictions.csv) y [verificación independiente](../artifacts/results/P025_20261013-173536/verification.json). Las matrices y métricas por clase de todos los modelos, incluidas CV y sensibilidad, permanecen en artifacts/. Código, versiones, configuración, semillas y particiones conservan trazabilidad técnica y Git local.
