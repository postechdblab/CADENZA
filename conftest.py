"""
Root conftest — resolves 'import cadenza' to this directory.

NOTE: This file is only needed while cadenza-new lives inside /app alongside
the legacy cadenza package.  When cadenza-new becomes its own repository,
delete this file entirely and use a standard `pip install -e .` workflow.
"""
import importlib.util
import sys
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)

# Remove stale cadenza modules that may have been loaded from /app/cadenza/
for key in list(sys.modules):
    if key == "cadenza" or key.startswith("cadenza."):
        del sys.modules[key]

# Ensure this directory is at the front of sys.path
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

# Register this directory as the 'cadenza' package
_spec = importlib.util.spec_from_file_location(
    "cadenza",
    str(Path(_THIS_DIR) / "__init__.py"),
    submodule_search_locations=[_THIS_DIR],
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["cadenza"] = _mod
_spec.loader.exec_module(_mod)
