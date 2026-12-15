"""Migración única: comprobar Git antes de retirar duplicados y sintetizar documentos."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import shutil
import subprocess

from utils.provenance import new_run, save_json, file_hash, verify_historical_sources


def main():
    out = new_run("organizacion")
    reference = subprocess.check_output(["git","rev-parse","historico-programas-001-025"],text=True).strip()
    tree = subprocess.check_output(["git","ls-tree","-r",reference],text=True)
    git_blobs = {line.split("\t",1)[1]:line.split("\t",1)[0].split()[2] for line in tree.splitlines()}
    blob_hashes = {}
    historical = []
    for manifest in sorted(Path("docs/programas").glob("*.sha256")):
        for line in manifest.read_text().splitlines():
            digest,path = line.split("  ",1)
            historical.append({"path":path,"sha256":digest})
            if file_hash(path)!=digest:
                raise ValueError("Copia histórica alterada: "+path)
    legacy_files = [p for p in Path("docs/programas").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    legacy_docs = sorted(Path("docs").glob("*.md"))
    for path in legacy_files+legacy_docs:
        blob = git_blobs[path.as_posix()]
        if blob not in blob_hashes:
            payload = subprocess.check_output(["git","cat-file","blob",blob])
            blob_hashes[blob] = hashlib.sha256(payload).hexdigest()
        if file_hash(path)!=blob_hashes[blob]:
            raise ValueError("Git no conserva exactamente: "+str(path))
    history = Path("artifacts/technical/history")
    history.mkdir(parents=True,exist_ok=True)
    registry_path = history/"registry.json"
    if registry_path.exists():
        raise ValueError("Migración ya registrada; no sobrescribir historial")
    commands = {p.name:p.read_text() for p in sorted(Path("docs/programas").glob("*_comando.sh"))}
    archive_paths = {p.as_posix():(history/p).as_posix() for p in legacy_docs}
    registry = {"git_commit":reference,"git_tag":"historico-programas-001-025",
                "git_blobs":{p.as_posix():git_blobs[p.as_posix()] for p in legacy_files+legacy_docs},
                "historical_hashes":historical,"commands":commands,"documentation_paths":archive_paths,
                "verified_unique_git_blobs":len(blob_hashes),"verified_files":len(legacy_files+legacy_docs),
                "legacy_program_ids":list(range(1,26)),"current_program_ids":{"001":"auditoria","002":"baseline","003":"resnet50"}}
    save_json(registry_path,registry)
    # Solo después de verificar cada versión en un commit local protegido.
    for path in legacy_docs:
        destination = Path(archive_paths[path.as_posix()])
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(path),destination)
    for path in list(Path("docs/programas").iterdir()):
        if path.is_dir():
            for directory,subdirs,files in os.walk(path):
                Path(directory).chmod(0o755)
            shutil.rmtree(path)
        elif path.name=="README.md":
            destination = history/path
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(path),destination)
        else:
            path.unlink()
    for number,name,module in (("001","auditoria","auditoria_dataset"),("002","baseline","exp01_baseline_directo"),("003","resnet50","exp02_resnet_svm_rf")):
        entry = Path("docs/programas")/f"{number}_{name}.py"
        entry.write_text(f'"""Programa {number}: delega en el módulo central, sin duplicar código."""\nfrom pathlib import Path\nimport sys\nsys.path.insert(0,str(Path(__file__).resolve().parents[2]))\nfrom experiments.{module} import main\n\nif __name__ == "__main__":\n    main()\n')
    Path("docs/indice_programas.md").write_text("""# Índice de programas principales

| Nº | Entrada | Función |
|---|---|---|
| 001 | [Auditoría](programas/001_auditoria.py) | Leer y comprobar espectros, metadatos, rejillas y duplicados. |
| 002 | [Baseline](programas/002_baseline.py) | Entrenar y validar SVM/Random Forest sobre los 2001 puntos originales. |
| 003 | [ResNet-50](programas/003_resnet50.py) | Renderizar curvas, extraer características congeladas y comparar SVM/Random Forest. |

Los programas delegan en los módulos del proyecto. El número identifica el programa; cada ejecución conserva por separado configuración, versión Git, hashes, ambiente y resultados en artifacts/.

Los identificadores históricos 001–025 correspondían a ejecuciones y se conservan en el registro técnico y la etiqueta Git local historico-programas-001-025. Esa numeración anterior no se reutiliza como identificador de ejecución.
""")
    Path("docs/bitacora.md").write_text("""# Bitácora científica

## 13 de octubre de 2026 — Auditoría y protocolo experimental

**Objetivo.** Comprobar la calidad de los espectros entregados y establecer una evaluación reproducible de los seis estados de flexión antes de comparar modelos.

**Metodología.** Se analizaron exclusivamente las seis carpetas permitidas: 100 mediciones por clase. Se separaron metadatos y filas numéricas, se verificaron rejillas y finitud y se compararon señales completas. Se estudiaron fechas, índices y posibles relaciones entre adquisiciones. Los originales se mantuvieron intactos.

**Resultados.** Los 600 archivos contienen 2001 puntos en una rejilla común de 1450–1650 nm, con paso de 0.1 nm. No se encontraron valores no finitos ni rejillas inconsistentes. Aparecieron siete grupos de señales idénticas con etiquetas diferentes: 16 archivos y 11 pares entre clases. La correlación temporal descriptiva de la señal media varió de 0.58 a 0.76.

**Observaciones.** Los índices y timestamps sugieren grupos relacionados, pero no confirman sesiones físicas independientes. Se conservaron las etiquetas originales y quedaron pendientes las unidades de desplazamiento/señal y el significado de la traza calculada.

**Conclusión y siguiente paso.** Se estableció una separación provisional de 480 entrenamiento y 120 prueba, con 80/20 por clase y grupos indivisibles. La comparación posterior debía ajustar todo preprocesamiento dentro de entrenamiento, preservar el test y reportar aparte una sensibilidad ante las etiquetas contradictorias.

## 13 de octubre de 2026 — Comparación de señales directas y ResNet-50

**Objetivo.** Comparar una línea base sobre los 2001 puntos originales con la metodología de curvas renderizadas, ResNet-50 congelada y clasificadores SVM/Random Forest.

**Metodología.** Se usaron las mismas particiones y cinco folds temporales por grupos. El escalado y los límites de las imágenes se aprendieron exclusivamente dentro de cada fold. Se seleccionaron candidatos mediante F1 macro de validación antes de evaluar conjuntamente el test. La cohorte principal conservó las 600 etiquetas originales. Una sensibilidad predefinida excluyó 16 registros conflictivos de entrenamiento y mantuvo el mismo test.

**Resultados.** F1 macro medio de validación: SVM directo 0.8388, RF directo 0.8995, ResNet+SVM 0.3401 y ResNet+RF 0.3886. Balanced accuracy final: 95.83 %, 93.33 %, 41.67 % y 50.83 %, respectivamente. El SVM directo cometió cuatro errores 0.5→0.3 y uno 0.3→0. La sensibilidad mantuvo el resultado de SVM directo y alcanzó 94.17 % con RF directo, sin alterar la conclusión comparativa.

**Observaciones.** La validación directa mostró variación entre tramos temporales. El bloque final no representa otra adquisición física. La compresión visual y el dominio del preentrenamiento podrían afectar ResNet, pero no se midió su contribución. Se conservaron métricas por clase, matrices, predicciones y las variantes evaluadas.

**Conclusión y siguiente paso.** Los vectores directos fueron más efectivos con esta representación y protocolo; ninguna accuracy demuestra mayor sensibilidad física. El test queda cerrado para decisiones futuras. Se recomienda una adquisición independiente y estudiar representaciones o regiones espectrales mediante validación agrupada.
""")
    design = json.loads(Path("artifacts/results/P020_20261013-172533/design.json").read_text())
    measured = json.loads(Path("artifacts/results/P022_20261013-172601/test_metrics.json").read_text())
    lines = ["# Avances científicos: clasificación de espectros de flexión", "",
             "**Proyecto Integrador — Reyes Núñez Claudio César · Dr. Miguel Torres Cisneros**", "",
             "## Pregunta y protocolo", "",
             "Se compararon SVM y Random Forest sobre señales originales de 2001 puntos y sobre características ResNet-50 extraídas de curvas renderizadas. Son seis condiciones etiquetadas 0, 0.3, 0.5, 1, 1.5 y 2; las unidades físicas siguen pendientes.", "",
             "El análisis principal conserva 600 registros y etiquetas: 480 entrenamiento y 120 prueba, 80/20 por clase. Se mantienen juntos ciclos inferidos, timestamps coincidentes y señales idénticas. Cinco folds progresivos por grupos seleccionan candidatos exclusivamente dentro de train; 228 muestras únicas se usan en validación. El test se evaluó una vez al final, después de congelar el diseño.", "",
             "## Comparación principal", "",
             "| Método | F1 macro CV, media ± DE | Balanced accuracy test | F1 macro test |",
             "|---|---:|---:|---:|"]
    labels = {"directo_svm":"SVM directo","directo_rf":"RF directo","resnet_svm":"ResNet + SVM","resnet_rf":"ResNet + RF"}
    for method,information in design["cohorts"]["principal"].items():
        cv = json.loads((Path(information["run_dir"])/"cv_metrics.json").read_text())
        for family,candidate in information["selection"]["selected"].items():
            key = f"{method}_{family}"
            value = cv[candidate]["f1_macro"]
            result = measured["principal"][key]
            lines.append(f"| {labels[key]} | {value['mean']:.4f} ± {value['std']:.4f} | {100*result['balanced_accuracy']:.2f} % | {result['f1_macro']:.4f} |")
    lines += ["", "Random Forest fue mejor en CV; SVM obtuvo el mayor resultado del bloque final. La desviación entre folds es descriptiva, no un intervalo de confianza. En este test balanceado, accuracy y balanced accuracy coinciden.", "",
              "![Comparación de F1 en validación y test](../artifacts/figures/P024_20261013-172940/comparacion_f1.png)", "",
              "## Errores relevantes", "",
              "SVM directo cometió cinco errores: cuatro 0.5→0.3 y uno 0.3→0. No hubo errores 0.3→0.5. Las clases críticas siguen mereciendo atención aunque el resultado global sea alto.", "",
              "| Clase | Precision SVM directo | Recall SVM directo | F1 SVM directo |", "|---|---:|---:|---:|"]
    for name,metrics in measured["principal"]["directo_svm"]["per_class"].items():
        lines.append(f"| {name} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} |")
    lines += ["", "![Matriz de confusión del SVM directo](../artifacts/figures/P024_20261013-172940/test_principal_directo_svm_counts.png)", "",
              "## Sensibilidad a las etiquetas contradictorias", "",
              "Se detectaron siete grupos de señales idénticas con distintas etiquetas, 16 archivos. El principal los conserva. La sensibilidad excluyó únicamente esos registros de train, antes de observar test: 584 registros, 464 train y el mismo test de 120. No se cambió ningún original ni se seleccionó retrospectivamente la cohorte más favorable.", "",
              "| Método | Balanced accuracy test, principal | Balanced accuracy test, sensibilidad |", "|---|---:|---:|"]
    for key in labels:
        lines.append(f"| {labels[key]} | {100*measured['principal'][key]['balanced_accuracy']:.2f} % | {100*measured['sensibilidad'][key]['balanced_accuracy']:.2f} % |")
    lines += ["", "## Alcance y conclusiones", "",
              "Los vectores directos superaron a esta representación ResNet en CV y test. Se probaron C=1 y 10 para SVM y profundidades None/20 para RF con 200 árboles; se seleccionaron C=10 y profundidad None. Las imágenes eran RGB 224×224, curvas negras sin texto y límites ajustados solo en train. ResNet permaneció congelada, con 2048 características observadas. Todas las variantes conservan sus registros técnicos.", "",
              "La separación temporal y los 67 grupos inferidos no acreditan independencia entre montajes. Hay variación importante entre tramos de CV. La compresión de 2001 puntos en una imagen y el dominio ImageNet son explicaciones posibles del menor rendimiento de ResNet, no causas demostradas. Clasificar bien no demuestra aumento de sensibilidad física ni resolución instrumental.", "",
              "## Siguiente paso y preguntas al asesor", "",
              "Priorizar una nueva adquisición intercalada, con identificadores de sesión, montaje y ciclo. Estudiar compresión/representaciones o regiones espectrales con CV agrupada; el test actual está cerrado para decisiones nuevas. Confirmar unidades mm/cm, definición de la señal y operación de Trace Type=Calculate, formato de fecha y origen de las señales idénticas con distintas etiquetas.", "",
              "## Evidencia disponible", "",
              "[Tablas y métricas completas](../artifacts/results/P024_20261013-172940/comparison.json), [predicciones de test](../artifacts/results/P022_20261013-172601/test_predictions.csv) y [verificación independiente](../artifacts/results/P025_20261013-173536/verification.json). Las matrices y métricas por clase de todos los modelos, incluidas CV y sensibilidad, permanecen en artifacts/. Código, versiones, configuración, semillas y particiones conservan trazabilidad técnica y Git local."]
    Path("report/avances.md").write_text("\n".join(lines)+"\n")
    count = verify_historical_sources()
    save_json(out/"migration.json",{"success":True,"historical_hashes_verified":count,"git_commit":reference,
              "retired_dependency_directories":25,"source_files_retained_in_git":len(legacy_files),
              "unique_git_blobs":len(blob_hashes),"documentation_archived":archive_paths,
              "main_entries":sorted(str(p) for p in Path("docs/programas").glob("*.py")),"registry_path":str(registry_path)})
    print(f"Versiones verificadas en Git: {count}; retiradas 25 carpetas repetidas; 3 entradas principales y un reporte consolidado.")


if __name__=="__main__":
    main()
