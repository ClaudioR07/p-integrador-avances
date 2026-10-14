# Bitácora científica

## Octubre de 2026 — Auditoría y protocolo experimental

**Objetivo.** Comprobar la calidad de los espectros entregados y establecer una evaluación reproducible de los seis estados de flexión antes de comparar modelos.

**Metodología.** Se analizaron exclusivamente las seis carpetas permitidas: 100 mediciones por clase. Se separaron metadatos y filas numéricas, se verificaron rejillas y finitud y se compararon señales completas. Se estudiaron fechas, índices y posibles relaciones entre adquisiciones. Los originales se mantuvieron intactos.

**Resultados.** Los 600 archivos contienen 2001 puntos en una rejilla común de 1450–1650 nm, con paso de 0.1 nm. No se encontraron valores no finitos ni rejillas inconsistentes. Aparecieron siete grupos de señales idénticas con etiquetas diferentes: 16 archivos y 11 pares entre clases. La correlación temporal descriptiva de la señal media varió de 0.58 a 0.76.

**Observaciones.** Los índices y timestamps sugieren grupos relacionados, pero no confirman sesiones físicas independientes. Se conservaron las etiquetas originales y quedaron pendientes las unidades de desplazamiento/señal y el significado de la traza calculada.

**Conclusión y siguiente paso.** Se estableció una separación provisional de 480 entrenamiento y 120 prueba, con 80/20 por clase y grupos indivisibles. La comparación posterior debía ajustar todo preprocesamiento dentro de entrenamiento, preservar el test y reportar aparte una sensibilidad ante las etiquetas contradictorias.

## Octubre de 2026 — Comparación de señales directas y ResNet-50

**Objetivo.** Comparar una línea base sobre los 2001 puntos originales con la metodología de curvas renderizadas, ResNet-50 congelada y clasificadores SVM/Random Forest.

**Metodología.** Se usaron las mismas particiones y cinco folds temporales por grupos. El escalado y los límites de las imágenes se aprendieron exclusivamente dentro de cada fold. Se seleccionaron candidatos mediante F1 macro de validación antes de evaluar conjuntamente el test. La cohorte principal conservó las 600 etiquetas originales. Una sensibilidad predefinida excluyó 16 registros conflictivos de entrenamiento y mantuvo el mismo test.

**Resultados.** F1 macro medio de validación: SVM directo 0.8388, RF directo 0.8995, ResNet+SVM 0.3401 y ResNet+RF 0.3886. Balanced accuracy final: 95.83 %, 93.33 %, 41.67 % y 50.83 %, respectivamente. El SVM directo cometió cuatro errores 0.5→0.3 y uno 0.3→0. La sensibilidad mantuvo el resultado de SVM directo y alcanzó 94.17 % con RF directo, sin alterar la conclusión comparativa.

**Observaciones.** La validación directa mostró variación entre tramos temporales. El bloque final no representa otra adquisición física. Un diagnóstico posterior sobre los modelos guardados obtuvo F1 de entrenamiento cercano a 0.981 en los cuatro métodos, frente a 0.340/0.389 en CV de ResNet: brecha compatible con sobreajuste. No se reajustaron modelos ni se volvió a predecir test. El diagnóstico no compara entrenamiento y validación del mismo modelo por fold. La compresión visual y el dominio del preentrenamiento podrían afectar ResNet, pero no se midió su contribución.

**Conclusión y siguiente paso.** Los vectores directos fueron más efectivos con esta representación y protocolo; ninguna accuracy demuestra mayor sensibilidad física ni ausencia de sobreajuste. El test queda cerrado para decisiones futuras. Se recomienda una adquisición independiente, curvas de aprendizaje y estudiar regularización mediante validación agrupada.

## Octubre de 2026 — Comprobación de reproducción para la entrega al asesor

**Objetivo.** Comprobar que el código permite repetir los resultados presentados y dejar explícitos los hiperparámetros utilizados, conforme al requisito del asesor.

**Metodología.** Se leyeron los parámetros efectivos de los ocho modelos guardados y se repitió la comparación con las mismas configuraciones, semillas, particiones y folds. Se reentrenaron los clasificadores, se congeló su selección y se repitió la evaluación del test conocido. Se regeneraron curvas desde CSV; ResNet reutilizó la caché identificada por pesos y transformación. Los originales y resultados anteriores se conservaron.

**Resultados.** Coincidieron las 3584 predicciones de CV y las 960 de test de ambos escenarios. Las métricas coincidieron con tolerancia absoluta de 1e-12. Todos los SVM seleccionaron C=10 con kernel RBF; todos los Random Forest utilizaron 200 árboles y profundidad sin límite impuesto. La semilla fue 20261013.

**Observaciones.** La comprobación se realizó en el entorno local CPU. Reutilizar el test para reproducir resultados no aporta una nueva validación independiente ni autoriza ajustes basados en él.

**Conclusión y siguiente paso.** La comparación quedó reproducida localmente y dispone de una entrada que encadena sus etapas. La entrega debe incluir módulos auxiliares, configuraciones, particiones, datos válidos y versiones; después se comprobará la reproducción en otro equipo y la generalización con nuevas adquisiciones.

## Octubre de 2026 — Preparación y comprobación de la entrega ejecutable

**Objetivo.** Entregar al asesor el código necesario para obtener los resultados presentados, con documentación clara y referencias verificables.

**Metodología.** Se exportaron los programas utilizados y sus módulos auxiliares, configuraciones, particiones y resultados de referencia. Se ejecutó esa selección desde una carpeta aislada, sin modelos, imágenes ni caché de características previos. Los CSV originales se proporcionaron mediante acceso de lectura y los pesos oficiales se suministraron localmente. Se reutilizó el entorno CPU con versiones bloqueadas. La ejecución produjo entrenamiento, validación, evaluación, diagnóstico y parámetros efectivos.

**Resultados.** En 152 segundos se reentrenaron ocho clasificadores. Coincidieron las 3584 predicciones de CV, las 960 de test y las 1920 de entrenamiento de la cohorte principal, así como los hiperparámetros. Las métricas mantuvieron coincidencia a tolerancia de 1e-12. La extracción de ResNet partió de una caché vacía.

**Observaciones.** Los datos originales quedan fuera del repositorio de entrega. Se verificó también la ejecución completa sin el archivo de instrucciones del agente, que se excluye de la publicación por indicación del estudiante. La comprobación se realizó en el mismo entorno local y no equivale a validar otra instalación o adquisición. El test conocido no se utilizó para ajustar el diseño.

**Conclusión y siguiente paso.** La entrega mínima reproduce los resultados y conserva su evidencia. Se prepara como repositorio privado y ZIP, con instrucciones para colocar los originales. Corresponde entregar al asesor y comprobar posteriormente su ejecución en otro equipo.
