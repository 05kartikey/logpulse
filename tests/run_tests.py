"""Runs every test_* function in tests/test_*.py without needing pytest.   python tests/run_tests.py"""
import importlib.util
import sys
import traceback
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
passed = failed = 0
for f in sorted(here.glob("test_*.py")):
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        try:
            getattr(mod, name)()
            passed += 1
            print(f"  PASS  {f.stem}.{name}")
        except Exception:
            failed += 1
            print(f"  FAIL  {f.stem}.{name}\n{traceback.format_exc(limit=2)}")
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
