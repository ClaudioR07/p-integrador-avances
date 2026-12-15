"""Entrada numerada de pruebas y compilación, sin entrenamiento."""
from pathlib import Path
import ast
import os
import unittest

from utils.provenance import new_run, save_json


def main():
    out = new_run("tests")
    bundle = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0])
    checked = []
    for folder in ("datasets","preprocessing","features","models","engine","evaluation","utils","experiments","tests"):
        for path in sorted((bundle/folder).glob("*.py")):
            ast.parse(path.read_text(),filename=str(path))
            checked.append(str(path.relative_to(bundle)))
    suite = unittest.defaultTestLoader.discover(str(bundle/"tests"),pattern="test_*.py",top_level_dir=str(bundle))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    save_json(out / "tests.json",{"run":result.testsRun,"failures":[(str(t),trace) for t,trace in result.failures],
                                  "errors":[(str(t),trace) for t,trace in result.errors],"skipped":[(str(t),reason) for t,reason in result.skipped],
                                  "success":result.wasSuccessful(),"syntax_checked":checked})
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
