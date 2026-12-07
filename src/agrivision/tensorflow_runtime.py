import importlib
import os
import sys
from pathlib import Path


def load_tensorflow():
    candidates = []
    configured_path = os.environ.get("AGRIVISION_TENSORFLOW_PATH")
    if configured_path:
        candidates.append(Path(configured_path))
    if os.name == "nt":
        candidates.append(Path(r"C:\tf"))

    for candidate in candidates:
        if (candidate / "tensorflow" / "__init__.py").is_file():
            resolved = str(candidate.resolve())
            if resolved in sys.path:
                sys.path.remove(resolved)
            sys.path.insert(0, resolved)

    try:
        return importlib.import_module("tensorflow")
    except ImportError:
        for module_name in tuple(sys.modules):
            if module_name == "tensorflow" or module_name.startswith("tensorflow."):
                del sys.modules[module_name]
        raise
