import unittest
import numpy as np
from sklearn.metrics import classification_report, balanced_accuracy_score

from models.classical import make_candidates
from evaluation.metrics import classification_metrics


class ClassicalTests(unittest.TestCase):
    def test_scaler_fits_train_and_remains_fixed_on_validation(self):
        config = {"svm_C":[1.],"svm_kernel":"rbf","svm_gamma":"scale","rf_max_depth":[],"n_jobs":1}
        model = make_candidates(config,123)["svm_C1"]
        train = np.array([[0.,1.],[2.,3.],[4.,5.],[6.,7.]])
        model.fit(train,[0,0,1,1])
        mean = model.named_steps["scale"].mean_.copy()
        np.testing.assert_array_equal(mean,[3.,4.])
        model.predict(np.array([[1e6,-1e6]]))
        np.testing.assert_array_equal(model.named_steps["scale"].mean_,mean)

    def test_metrics_match_sklearn_on_imbalanced_multiclass_case(self):
        truth = [0,0,0,1,1,2,3,4,5,5]
        pred = [0,0,1,2,1,1,3,4,5,4]
        metrics = classification_metrics(truth,pred)
        report = classification_report(truth,pred,labels=list(range(6)),output_dict=True,zero_division=0)
        self.assertAlmostEqual(metrics["balanced_accuracy"],balanced_accuracy_score(truth,pred))
        for ours,theirs in (("precision_macro","precision"),("recall_macro","recall"),("f1_macro","f1-score")):
            self.assertAlmostEqual(metrics[ours],report["macro avg"][theirs])
