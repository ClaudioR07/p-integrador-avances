"""Métricas multiclase en orden fijo, calculables sin paquetes externos."""
from datasets.loader import CLASS_NAMES


def classification_metrics(y_true, y_pred):
    if len(y_true) != len(y_pred) or not len(y_true):
        raise ValueError("Etiquetas vacías o dimensiones incompatibles")
    matrix = [[0]*6 for _ in range(6)]
    for a, b in zip(y_true, y_pred):
        if int(a) != a or int(b) != b or not (0 <= a < 6 and 0 <= b < 6):
            raise ValueError("Índices de clase fuera de 0..5")
        matrix[int(a)][int(b)] += 1
    per_class = {}
    for k, name in enumerate(CLASS_NAMES):
        tp = matrix[k][k]
        support = sum(matrix[k])
        predicted = sum(row[k] for row in matrix)
        precision = tp/predicted if predicted else 0.0
        recall = tp/support if support else 0.0
        per_class[name] = {"precision":precision,"recall":recall,
                           "f1":2*precision*recall/(precision+recall) if precision+recall else 0.,
                           "support":support}
    supported = [v["recall"] for v in per_class.values() if v["support"]]
    return {"class_order":CLASS_NAMES,"accuracy":sum(matrix[k][k] for k in range(6))/len(y_true),
            "balanced_accuracy":sum(supported)/len(supported),
            "precision_macro":sum(v["precision"] for v in per_class.values())/6,
            "recall_macro":sum(v["recall"] for v in per_class.values())/6,
            "f1_macro":sum(v["f1"] for v in per_class.values())/6,
            "per_class":per_class,"confusion_matrix":matrix,
            "critical_errors":{"0.3_to_0.5":matrix[1][2],"0.5_to_0.3":matrix[2][1]}}
