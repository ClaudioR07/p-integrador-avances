"""Comprobar conservación de versiones y fallos sin duplicar documentación."""
from pathlib import Path
import json
import os
import tempfile
import unittest

from utils.provenance import run_registered, source_state


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.original_cwd = Path.cwd()
        os.chdir(self.temporary.name)
        self.addCleanup(self.restore)
        Path("CLAUDE.md").write_text("Fixture de prueba; no datos experimentales.\n")
        Path("scripts").mkdir()
        Path("docs/programas").mkdir(parents=True)
        Path("docs/bitacora.md").write_text("Bitácora científica intacta.\n")

    def restore(self):
        os.chdir(self.original_cwd)
        self.temporary.cleanup()

    def test_failure_records_status_without_changing_logbook_or_copying_modules(self):
        script = Path("scripts/fixture_failure.py")
        script.write_text("print('fallo controlado de prueba')\nraise SystemExit(7)\n")
        self.assertEqual(run_registered(script,[]),7)
        directory = next(Path("artifacts/results").iterdir())
        self.assertEqual(json.loads((directory/"status.json").read_text())["returncode"],7)
        self.assertIn("fallo controlado",(directory/"terminal.log").read_text())
        self.assertEqual(Path("docs/bitacora.md").read_text(),"Bitácora científica intacta.\n")
        self.assertEqual(list(Path("docs/programas").iterdir()),[])

    def test_without_git_retains_distinct_essential_versions_by_hash(self):
        script = Path("scripts/fixture.py")
        script.write_text("value = 1\n")
        first = source_state()
        second = source_state()
        self.assertEqual(first["source_sha256"],second["source_sha256"])
        store = Path(first["unique_versions_dir"])
        count = len(list(store.iterdir()))
        script.write_text("value = 2\n")
        third = source_state()
        old_hash = first["source_sha256"][script.as_posix()]
        new_hash = third["source_sha256"][script.as_posix()]
        self.assertNotEqual(old_hash,new_hash)
        self.assertEqual((store/old_hash).read_text(),"value = 1\n")
        self.assertEqual((store/new_hash).read_text(),"value = 2\n")
        self.assertEqual(len(list(store.iterdir())),count+1)
