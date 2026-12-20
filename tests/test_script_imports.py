"""Exercise the import order used by the CPU setup instructions."""
import os
from pathlib import Path
import subprocess
import sys


def test_local_scripts_with_a_praxis_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "vendor" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "__init__.py").touch()
    # An installed package wins over an implicit namespace even when that
    # namespace appears earlier on the search path.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(root), str(scripts.parent)))
    script = """
from importlib.util import find_spec
from pathlib import Path
import sys
for name in ("record_praxis_research", "preflight_cosmos_gpu", "run_native_pilot"):
    path = find_spec("scripts." + name)
    if path is None or Path(path.origin) != Path(sys.argv[1]) / "scripts" / (name + ".py"):
        raise RuntimeError(f"Could not resolve local script {name}")
"""
    subprocess.run([sys.executable, "-B", "-c", script, str(root)], env=env, cwd=tmp_path, check=True)
