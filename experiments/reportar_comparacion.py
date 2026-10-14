"""Tablas, figuras y reporte español obtenidos de predicciones guardadas."""
from pathlib import Path
import argparse
import csv
import json
import math
import os

from datasets.loader import CLASS_NAMES
from evaluation.confusion import save_confusion
from utils.provenance import new_run, save_json, file_hash


def write_csv(path,rows):
    with Path(path).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_replication(design, test_dir, out):
    """Contrastar métricas y predicciones nuevas con la referencia congelada."""
    reference_path = Path(design["replication"]["reference_design"])
    if file_hash(reference_path) != design["replication"]["reference_sha256"]:
        raise ValueError("La referencia de replicación fue modificada")
    reference = json.loads(reference_path.read_text())
    receipt_path = reference_path.parent / "test_access_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt["design_sha256"] != file_hash(reference_path):
        raise ValueError("El test de referencia corresponde a otro diseño")
    reference_test = Path(receipt["results_dir"])
    sources = {str(reference_path):file_hash(reference_path), str(receipt_path):file_hash(receipt_path)}

    def read_json(path, expected=None):
        path = Path(path)
        digest = file_hash(path)
        if expected is not None and digest != expected:
            raise ValueError("Entrada de comparación modificada: " + str(path))
        sources[str(path)] = digest
        return json.loads(path.read_text())

    def same(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
        return a == b

    def predictions(path, keys, expected=None):
        path = Path(path)
        digest = file_hash(path)
        if expected is not None and digest != expected:
            raise ValueError("Predicciones de referencia modificadas")
        sources[str(path)] = digest
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        result = {tuple(row[key] for key in keys):(row["true_index"],row["predicted_index"]) for row in rows}
        if len(result) != len(rows):
            raise ValueError("Predicciones duplicadas en una partición/modelo")
        return result

    comparisons, n_cv_predictions = {}, 0
    for cohort, methods in design["cohorts"].items():
        for method, info in methods.items():
            old = reference["cohorts"][cohort][method]
            new_cv = read_json(Path(info["run_dir"])/"cv_metrics.json", info["cv_metrics_sha256"])
            old_cv = read_json(Path(old["run_dir"])/"cv_metrics.json", old["cv_metrics_sha256"])
            new_pred = predictions(Path(info["run_dir"])/"cv_predictions.csv", ("candidate","fold","sample_id"), info["cv_predictions_sha256"])
            old_pred = predictions(Path(old["run_dir"])/"cv_predictions.csv", ("candidate","fold","sample_id"), old["cv_predictions_sha256"])
            n_cv_predictions += len(new_pred)
            comparisons[f"{cohort}_{method}"] = {
                "selected_match":info["selection"]["selected"] == old["selection"]["selected"],
                "split_match":info["selection"]["split_sha256"] == old["selection"]["split_sha256"],
                "cv_metrics_match":same(new_cv,old_cv), "cv_predictions_match":new_pred == old_pred,
            }
    old_completed = read_json(reference_test/"test_completed.json")
    if old_completed["design_sha256"] != file_hash(reference_path):
        raise ValueError("Resultados de referencia correspondientes a otro diseño")
    old_metrics = read_json(reference_test/"test_metrics.json",old_completed["results_sha256"])
    new_metrics = read_json(test_dir/"test_metrics.json")
    metric_keys = ("class_order","accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro","per_class","confusion_matrix","critical_errors","candidate","n_test")
    test_match = all(same({key:value[key] for key in metric_keys},
                          {key:old_metrics[cohort][method][key] for key in metric_keys})
                     for cohort, methods in new_metrics.items() for method,value in methods.items())
    new_pred = predictions(test_dir/"test_predictions.csv", ("cohort","method","sample_id"))
    old_pred = predictions(reference_test/"test_predictions.csv", ("cohort","method","sample_id"))
    success = all(all(value.values()) for value in comparisons.values()) and test_match and new_pred == old_pred
    save_json(out/"replicacion.json",{
        "success":success, "comparisons":comparisons, "test_metrics_match":test_match,
        "test_predictions_match":new_pred == old_pred,
        "n_cv_predictions_compared":n_cv_predictions, "n_test_predictions_compared":len(new_pred),
        "metric_absolute_tolerance":1e-12, "source_sha256":sources,
        "scope":"Repetición local del protocolo conocido; no nuevo test independiente",
    })
    if not success:
        raise ValueError("La réplica difiere de la referencia; consultar replicacion.json")
    print("Replicación verificada:",n_cv_predictions,"predicciones CV y",len(new_pred),"de test coinciden",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design",type=Path,required=True)
    parser.add_argument("--test",type=Path,required=True)
    parser.add_argument("--preserve-report", action="store_true",
                        help="Guardar el reporte en la nueva ejecución y conservar el reporte académico")
    parser.add_argument("--diagnostic", type=Path, help="Diagnóstico de entrenamiento de los modelos de esta réplica")
    parser.add_argument("--parameters", type=Path, help="Parámetros efectivos exportados de estos modelos")
    args = parser.parse_args()
    out = new_run("report",{"design":str(args.design),"design_sha256":file_hash(args.design),"test":str(args.test),
                            "preserve_report":args.preserve_report})
    design = json.loads(args.design.read_text())
    test = json.loads((args.test/"test_metrics.json").read_text())
    completed = json.loads((args.test/"test_completed.json").read_text())
    if completed["design_sha256"] != file_hash(args.design) or completed["results_sha256"] != file_hash(args.test/"test_metrics.json"):
        raise ValueError("Resultados de otro diseño o métricas alteradas")
    if "replication" in design:
        verify_replication(design, args.test, out)
    diagnostic = json.loads(args.diagnostic.read_text()) if args.diagnostic else None
    if diagnostic:
        for method,info in design["cohorts"]["principal"].items():
            for model in info["selection"]["model_files"].values():
                if diagnostic["source_sha256"].get(model["path"]) != model["sha256"]:
                    raise ValueError("El diagnóstico procede de otros modelos")
    parameters = json.loads(args.parameters.read_text()) if args.parameters else None
    if parameters:
        for cohort,methods in design["cohorts"].items():
            for method,info in methods.items():
                for family,candidate in info["selection"]["selected"].items():
                    if parameters["parameters"][cohort][method]["models"][family]["model_sha256"] != info["selection"]["model_files"][candidate]["sha256"]:
                        raise ValueError("Los parámetros proceden de otros modelos")
    cv_rows,test_rows,class_rows_cv,class_rows_test = [],[],[],[]
    figures = Path("artifacts/figures")/out.name
    detailed = {}
    for cohort,methods in design["cohorts"].items():
        detailed[cohort] = {}
        for method,information in methods.items():
            selection = information["selection"]
            directory = Path(information["run_dir"])
            cv = json.loads((directory/"cv_metrics.json").read_text())
            for family,candidate in selection["selected"].items():
                key = f"{method}_{family}"
                validation = cv[candidate]
                pooled = validation["pooled_validation"]
                final = test[cohort][key]
                cv_rows.append({"cohort":cohort,"method":key,"candidate":candidate,
                    **{f"{metric}_{stat}":validation[metric][stat] for metric in ("accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro") for stat in ("mean","std")},
                    "n_unique_validation":sum(v["support"] for v in pooled["per_class"].values()),
                    "pooled_0.3_to_0.5":pooled["critical_errors"]["0.3_to_0.5"],"pooled_0.5_to_0.3":pooled["critical_errors"]["0.5_to_0.3"]})
                test_rows.append({"cohort":cohort,"method":key,"candidate":candidate,
                    **{metric:final[metric] for metric in ("accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro")},
                    "n_test":final["n_test"],"0.3_to_0.5":final["critical_errors"]["0.3_to_0.5"],"0.5_to_0.3":final["critical_errors"]["0.5_to_0.3"]})
                for name in CLASS_NAMES:
                    class_rows_cv.append({"cohort":cohort,"method":key,"class_name":name,**pooled["per_class"][name]})
                    class_rows_test.append({"cohort":cohort,"method":key,"class_name":name,**final["per_class"][name]})
                save_confusion(pooled["confusion_matrix"],f"CV progresiva agrupada: {cohort}, {key}",figures,f"cv_{cohort}_{key}")
                save_confusion(final["confusion_matrix"],f"Test temporal: {cohort}, {key}",figures,f"test_{cohort}_{key}")
                detailed[cohort][key] = {"candidate":candidate,"cv":validation,"test":final}
    for filename,rows in (("comparacion_cv.csv",cv_rows),("comparacion_test.csv",test_rows),
                          ("clases_cv.csv",class_rows_cv),("clases_test.csv",class_rows_test)):
        write_csv(out/filename,rows)
    save_json(out/"comparison.json",detailed)
    os.environ.setdefault("MPLCONFIGDIR",str(Path("artifacts/results/matplotlib_cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for axis,cohort in zip(axes,("principal","sensibilidad")):
        rows = [r for r in cv_rows if r["cohort"]==cohort]
        final = [r for r in test_rows if r["cohort"]==cohort]
        x = np.arange(len(rows))
        axis.errorbar(x-.06,[r["f1_macro_mean"] for r in rows],yerr=[r["f1_macro_std"] for r in rows],
                      fmt="o",capsize=4,label="CV: media ± DE entre folds")
        axis.scatter(x+.06,[r["f1_macro"] for r in final],marker="s",label="Test final")
        axis.set_xticks(x,[r["method"].replace("_","\n") for r in rows])
        axis.set_ylim(0,1.05)
        axis.set_ylabel("F1 macro")
        axis.set_title(cohort)
        axis.grid(axis="y",alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle("Comparación inicial: espectros directos y ResNet-50 congelada")
    fig.savefig(figures/"comparacion_f1.png",dpi=180)
    fig.savefig(figures/"comparacion_f1.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    path = out / "avances_reproducidos.md" if args.preserve_report else Path("report/avances.md")
    path.parent.mkdir(parents=True,exist_ok=True)
    academic = ["# Avances científicos: comparación de modelos", "",
                "## Objetivo y metodología", "",
                "Comparar espectros originales y características ResNet-50 mediante SVM/Random Forest, con particiones comunes y preprocesamiento aprendido solo dentro de train. Los candidatos se seleccionan por F1 macro CV antes de abrir el test final. La sensibilidad ante etiquetas contradictorias se reporta aparte.", "",
                "## Resultados principales", "",
                "| Cohorte | Método | F1 macro CV, media ± DE | Balanced accuracy test | F1 macro test |",
                "|---|---|---:|---:|---:|"]
    if "replication" in design:
        academic[2:2] = ["**Replicación:** se repitió el protocolo y el test ya observados; no constituye una nueva validación independiente.", ""]
    for cv_row,test_row in zip(cv_rows,test_rows):
        academic.append(f"| {cv_row['cohort']} | {cv_row['method']} | {cv_row['f1_macro_mean']:.4f} ± {cv_row['f1_macro_std']:.4f} | {100*test_row['balanced_accuracy']:.2f} % | {test_row['f1_macro']:.4f} |")
    if diagnostic:
        academic += ["", "## Entrenamiento, validación y test: cohorte principal", "",
                     "| Método | F1 macro entrenamiento | F1 macro CV, media | F1 macro test |",
                     "|---|---:|---:|---:|"]
        for method,values in diagnostic["metrics"].items():
            academic.append(f"| {method} | {values['train']['f1_macro']:.4f} | {values['cv_mean_std']['f1_macro']['mean']:.4f} | {values['test_saved']['f1_macro']:.4f} |")
        academic += ["", "Train corresponde al ajuste final completo; CV usa modelos de folds con menos muestras. La comparación es descriptiva y no una brecha pareada por fold. Una brecha grande es compatible con sobreajuste; los buenos resultados directos todavía requieren nuevas adquisiciones."]
    if parameters:
        academic += ["", "## Hiperparámetros efectivos", "",
                     "| Cohorte | Método | Configuración |", "|---|---|---|"]
        for cohort,methods in parameters["parameters"].items():
            for method,info in methods.items():
                svm = info["models"]["svm"]["classifier_parameters"]
                rf = info["models"]["rf"]["classifier_parameters"]
                academic.append(f"| {cohort} | {method} SVM | C={svm['C']:g}; kernel={svm['kernel']}; gamma={svm['gamma']}; semilla={svm['random_state']} |")
                academic.append(f"| {cohort} | {method} RF | árboles={rf['n_estimators']}; profundidad={rf['max_depth']}; max_features={rf['max_features']}; min_samples_leaf={rf['min_samples_leaf']}; semilla={rf['random_state']} |")
    plot_path = Path(os.path.relpath(figures/"comparacion_f1.png", path.parent)).as_posix()
    academic += ["",f"![Comparación de F1 macro]({plot_path})", "",
                 "## Observaciones y conclusión", "",
                 "Las particiones agrupadas y temporales controlan las dependencias identificadas, pero no confirman independencia física entre adquisiciones. La desviación entre folds es descriptiva. La cohorte principal conserva las etiquetas entregadas; la sensibilidad no se usa para escoger retrospectivamente el escenario más favorable. Una accuracy alta no demuestra mejora de sensibilidad física.", "",
                 "## Siguiente paso", "",
                 "Validar con una nueva adquisición y seleccionar diseños posteriores exclusivamente mediante CV agrupada. El test ya observado queda cerrado para decisiones nuevas.", "",
                 "Las métricas por clase, matrices, variantes, predicciones, configuraciones y versiones completas permanecen en los resultados técnicos de esta comparación."]
    path.write_text("\n".join(academic)+"\n")
    save_json(out/"report_artifacts.json",{"report_path":str(path),"report_sha256":file_hash(path),"figures":str(figures),
              "comparison_sha256":file_hash(out/"comparison.json"),"source_test_sha256":file_hash(args.test/"test_metrics.json"),
              "diagnostic_path":str(args.diagnostic) if args.diagnostic else None,
              "diagnostic_sha256":file_hash(args.diagnostic) if args.diagnostic else None,
              "parameters_path":str(args.parameters) if args.parameters else None,
              "parameters_sha256":file_hash(args.parameters) if args.parameters else None})
    for r in cv_rows:
        print(r["cohort"],r["method"],"CV BA",r["balanced_accuracy_mean"],"CV F1",r["f1_macro_mean"],"std",r["f1_macro_std"],flush=True)
    print("Reporte:",path,"Tablas:",out,"Figuras:",figures,flush=True)


if __name__ == "__main__":
    main()
