import unittest
from evaluation.metrics import classification_metrics


class MetricsTests(unittest.TestCase):
    def test_perfect_multiclass(self):
        metrics = classification_metrics(list(range(6)),list(range(6)))
        for name in ("accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro"):
            self.assertEqual(metrics[name],1.)
        self.assertEqual(len(metrics["confusion_matrix"]),6)

    def test_critical_direction_and_known_f1(self):
        metrics = classification_metrics(list(range(6)),[0,2,1,3,4,5])
        self.assertEqual(metrics["critical_errors"],{"0.3_to_0.5":1,"0.5_to_0.3":1})
        self.assertAlmostEqual(metrics["f1_macro"],4/6)

    def test_balanced_differs_from_accuracy(self):
        metrics = classification_metrics([0]*9+[1],[0]*10)
        self.assertAlmostEqual(metrics["accuracy"],.9)
        self.assertAlmostEqual(metrics["balanced_accuracy"],.5)

    def test_invalid_inputs(self):
        for truth,pred in (([],[]),([0],[1,2]),([6],[0]),([.5],[0])):
            with self.assertRaises(ValueError):
                classification_metrics(truth,pred)
