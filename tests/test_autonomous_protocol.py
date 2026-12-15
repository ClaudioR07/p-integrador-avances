import json
from pathlib import Path
import unittest

from datasets.splits import check_split, check_folds
from experiments.exp01_baseline_directo import load_protocol


class AutonomousProtocolTests(unittest.TestCase):
    def test_both_cohorts_and_inherited_holdout(self):
        main_config,main,records = load_protocol(Path("configs/sesion02_principal.json"))
        sens_config,sens,reduced = load_protocol(Path("configs/sesion02_sensibilidad.json"))
        old = json.loads(Path(main["source_split"]).read_text())
        self.assertEqual(main["train_ids"],old["train_ids"])
        self.assertEqual(main["test_ids"],old["test_ids"])
        self.assertEqual(main["validation_folds"],old["validation_folds"])
        self.assertEqual(sens["test_ids"],main["test_ids"])
        self.assertEqual(len(records),600)
        self.assertEqual(len(reduced),584)
        self.assertEqual(len(sens["train_ids"]),464)
        check_split(reduced,sens)
        check_folds(reduced,sens)
        labels_by_hash = {}
        for r in reduced:
            labels_by_hash.setdefault(r["signal_sha256"],set()).add(r["class_index"])
        self.assertTrue(all(len(labels)==1 for labels in labels_by_hash.values()))
