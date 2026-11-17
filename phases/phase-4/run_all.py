"""Rerun every listed notebook from scratch, then all tests, and write reports/phase4_checks.txt.

    python run_all.py
Needs: pip install -r requirements.txt  (Python 3.10 or newer).  Add each new notebook to NOTEBOOKS as you build it.
"""
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ["16_forecast"]   # the Phase 3 notebooks were archived (see README, Cleanup log); add each Phase 4 notebook here as you build it


def kernel_env():
    """Notebooks must run in the SAME Python as this script (and as pytest). A temporary Jupyter kernel called python3 that points at
    sys.executable is put first in the kernel search path, so a kernel installed earlier for another environment cannot be picked up by mistake."""
    d = Path(tempfile.mkdtemp())
    k = d / "kernels" / "python3"
    k.mkdir(parents=True)
    (k / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"], "display_name": "Python 3", "language": "python"}))
    env = dict(os.environ)
    env["JUPYTER_PATH"] = str(d) + os.pathsep + env.get("JUPYTER_PATH", "")
    return env


def run(cmd, cwd, env=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)


def main():
    t0, lines = time.time(), []
    (ROOT / "reports").mkdir(exist_ok=True)
    env = kernel_env()
    import numpy, pandas, sklearn
    lines.append(f"python {platform.python_version()} | pandas {pandas.__version__} | numpy {numpy.__version__} | scikit-learn {sklearn.__version__}")
    for nb in NOTEBOOKS:
        t = time.time()
        r = run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", f"{nb}.ipynb"], ROOT / "notebooks", env)
        ok = r.returncode == 0
        lines.append(f"notebook {nb:28s} {'OK' if ok else 'FAILED'}  {time.time() - t:5.1f}s")
        if not ok:
            print(r.stderr[-1500:])
            break
    r = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--color=no", "tests/"], ROOT)
    summary = [ln for ln in r.stdout.splitlines() if "passed" in ln or "failed" in ln]
    lines.append("pytest: " + (summary[-1] if summary else "no result"))
    lines.append(f"total run time: {time.time() - t0:.0f}s")
    (ROOT / "reports" / "phase4_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
