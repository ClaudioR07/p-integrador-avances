import json
from pathlib import Path
import unittest

from datasets.loader import CLASS_NAMES
from datasets.splits import propose_split, check_split, forward_group_folds, check_folds


def fixtures():
    return [{"sample_id":f"{cycle}_{label}","path":f"unit-{cycle}.csv","class_name":name,
             "date_time_raw":f"26-07-22/{cycle//60:02}:{cycle%60:02}","signal_sha256":f"{cycle}_{label}"}
            for cycle in range(1,101) for label,name in enumerate(CLASS_NAMES)]


class SplitTests(unittest.TestCase):
    def test_exact_counts_determinism_and_no_overlap(self):
        records = fixtures()
        a,b = propose_split(records),propose_split(records)
        self.assertEqual(a,b)
        self.assertEqual(len(a["train_ids"]),480)
        self.assertEqual(len(a["test_ids"]),120)
        self.assertTrue(a["chronological_boundary"]["strict"])
        self.assertEqual(set(a["test_counts"].values()),{20})
        check_split(records,a)

    def test_cross_label_duplicates_join_entire_cycles(self):
        records = fixtures()
        records[0]["signal_sha256"] = records[-1]["signal_sha256"]
        split = propose_split(records)
        self.assertEqual(split["group_by_id"][records[0]["sample_id"]],split["group_by_id"][records[-1]["sample_id"]])
        check_split(records,split)

    def test_correlated_pair_union(self):
        records = fixtures()
        pair = {"a":records[0]["sample_id"],"b":records[-1]["sample_id"]}
        split = propose_split(records,[pair])
        self.assertEqual(split["group_by_id"][pair["a"]],split["group_by_id"][pair["b"]])

    def test_missing_class_cycle_rejected(self):
        with self.assertRaises(ValueError):
            propose_split(fixtures()[1:])

    def test_forward_folds_only_train_and_group_safe(self):
        split = propose_split(fixtures())
        tested = set()
        for fold in forward_group_folds(split):
            fit,val = set(fold["train_ids"]),set(fold["validation_ids"])
            self.assertFalse(fit & val)
            self.assertTrue(fit | val <= set(split["train_ids"]))
            self.assertFalse(tested & val)
            self.assertFalse({split["group_by_id"][s] for s in fit} & {split["group_by_id"][s] for s in val})
            tested |= val

    def test_real_proposal_and_folds(self):
        split_path = Path("artifacts/results/splits/P003_20261013-165147/split_propuesto.json")
        if not split_path.exists():
            self.skipTest("Artefacto histórico no disponible")
        split = json.loads(split_path.read_text())
        records = json.loads(Path(split["manifest_path"]).read_text())
        check_split(records,split)
        check_folds(records,split)
        self.assertEqual(len(split["train_ids"]),480)
        self.assertEqual(len(split["test_ids"]),120)
        by_id = {r["sample_id"]:r for r in records}
        for fold in split["validation_folds"]:
            fit,val = fold["train_ids"],fold["validation_ids"]
            self.assertFalse(set(fit)&set(val))
            for key in ("signal_sha256","date_time_raw"):
                self.assertFalse({by_id[s][key] for s in fit}&{by_id[s][key] for s in val})
            self.assertLess(max(by_id[s]["date_time_raw"] for s in fit),min(by_id[s]["date_time_raw"] for s in val))

    def test_cv_rejects_final_test_ids(self):
        records = fixtures()
        split = propose_split(records)
        split["validation_folds"] = forward_group_folds(split)
        split["validation_folds"][0]["validation_ids"].append(split["test_ids"][0])
        with self.assertRaises(ValueError):
            check_folds(records,split)
