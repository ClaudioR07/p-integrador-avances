from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

from predict_csv import (CsvValidationError, DEFAULT_MODEL_PATH, EXPECTED_FEATURES,
                         classify_csv, load_model, read_external_spectrum)


class PredictCsvTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

    def write_spectrum(self, name="external.csv", *, points=2001, start=1450.0,
                       step=0.1, invalid_signal_at=None):
        path = Path(self.temporary.name) / name
        rows = ["File,external.csv,", f"Sampling Points,{points},pt"]
        for index in range(points):
            signal = "nan" if index == invalid_signal_at else f"{0.001 + index * 1e-8:.9f}"
            rows.append(f"{start + index * step:.6f},{signal}")
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return path

    def test_reads_valid_external_csv(self):
        spectrum = read_external_spectrum(self.write_spectrum())
        self.assertEqual(len(spectrum.signal), EXPECTED_FEATURES)
        self.assertEqual(spectrum.wavelength[0], 1450.0)
        self.assertEqual(spectrum.wavelength[-1], 1650.0)

    def test_rejects_incorrect_point_count(self):
        with self.assertRaisesRegex(CsvValidationError, "2001 puntos"):
            read_external_spectrum(self.write_spectrum(points=2000))

    def test_rejects_incorrect_spectral_axis(self):
        with self.assertRaisesRegex(CsvValidationError, "1450--1650 nm"):
            read_external_spectrum(self.write_spectrum(start=1449.9))

    def test_rejects_nonfinite_signal(self):
        with self.assertRaisesRegex(CsvValidationError, "no finitos"):
            read_external_spectrum(self.write_spectrum(invalid_signal_at=100))

    def test_model_has_expected_dimension_and_infers_without_training(self):
        model = load_model()
        self.assertTrue(DEFAULT_MODEL_PATH.is_file())
        self.assertEqual(model.n_features_in_, EXPECTED_FEATURES)
        prediction = classify_csv(self.write_spectrum())
        self.assertIn(prediction.class_index, range(6))
        self.assertEqual(set(prediction.probabilities), {"0", "0.3", "0.5", "1", "1.5", "2"})
        self.assertAlmostEqual(sum(prediction.probabilities.values()), 1.0)
        self.assertGreaterEqual(prediction.seconds, 0.0)

    def test_command_line_classifies_external_csv(self):
        csv_path = self.write_spectrum("from_terminal.csv")
        project_root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, str(project_root / "predict_csv.py"), str(csv_path)],
            cwd=project_root,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Archivo analizado: from_terminal.csv", completed.stdout)
        self.assertIn("Clase predicha:", completed.stdout)
        self.assertIn("Probabilidades estimadas por Random Forest", completed.stdout)
