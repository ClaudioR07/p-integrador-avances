import json
from pathlib import Path
import tempfile
import unittest

from experiments.exp01_baseline_directo import load_protocol


class ProtocolTests(unittest.TestCase):
    def test_pending_protocol_stops_before_loading_data_or_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            split = Path(directory)/"split.json"
            split.write_text(json.dumps({"status":"propuesta_pendiente_validacion"}))
            config = Path(directory)/"config.json"
            config.write_text(json.dumps({"protocol":{"split_path":str(split),"required_status":"aprobado_exploratorio"}}))
            with self.assertRaisesRegex(ValueError,"Protocolo pendiente"):
                load_protocol(config)
