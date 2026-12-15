from pathlib import Path
import tempfile
import unittest

from datasets.loader import read_spectrum, validate_spectrum, CLASS_NAMES, CLASS_VALUES


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name) / "Espectro 0mm"
        self.folder.mkdir()

    def write(self,text):
        path = self.folder / "unit_test.csv"
        path.write_text(text)
        return path

    def test_label_order(self):
        self.assertEqual(CLASS_NAMES,["0","0.3","0.5","1","1.5","2"])
        self.assertEqual(CLASS_VALUES,[0.,.3,.5,1.,1.5,2.])

    def test_metadata_not_predictors_and_hash_stable(self):
        path = self.write("File,unit_test.csv,\nDate/Time,26-07-22/06:54,\nSampling Points,2,pt\n1450,1e-3\n1450.1,2e-3\n")
        before = path.read_bytes()
        spectrum = read_spectrum(path)
        self.assertEqual(spectrum.signal,[.001,.002])
        self.assertEqual(spectrum.metadata["Sampling Points"],[["2","pt"]])
        self.assertEqual(read_spectrum(path).sha256,spectrum.sha256)
        self.assertEqual(before,path.read_bytes())

    def test_malformed_numeric_row_is_rejected(self):
        with self.assertRaises(ValueError):
            read_spectrum(self.write("1450,bad\n"))

    def test_extra_numeric_columns_rejected(self):
        with self.assertRaises(ValueError):
            read_spectrum(self.write("1450,1,2\n"))

    def test_late_metadata_rejected(self):
        with self.assertRaises(ValueError):
            read_spectrum(self.write("1450,1\nTrace,E\n"))

    def test_nonfinite_repeated_grid_and_dimension(self):
        issues = validate_spectrum(read_spectrum(self.write("1450,nan\n1450,inf\n")))
        self.assertIn("valores_no_finitos",issues)
        self.assertIn("longitudes_repetidas",issues)
        self.assertIn("dimension_no_2001",issues)

    def test_expected_grid(self):
        rows = "Sampling Points,2001,pt\n"+"".join(f"{1450+i*.1:.6f},0.001\n" for i in range(2001))
        self.assertEqual(validate_spectrum(read_spectrum(self.write(rows))),[])

    def test_disallowed_directory_rejected_before_read(self):
        with self.assertRaises(ValueError):
            read_spectrum(Path(self.temporary.name)/"otra_carpeta"/"no_existe.csv")

    def test_symlink_rejected(self):
        path = self.write("1450,1\n")
        link = self.folder / "link.csv"
        link.symlink_to(path)
        with self.assertRaises(ValueError):
            read_spectrum(link)
