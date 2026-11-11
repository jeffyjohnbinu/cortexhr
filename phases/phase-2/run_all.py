"""Run the Task 5, 6, 7 and 9 notebooks from scratch, re-save the models (Task 8), then all tests.

    python run_all.py
Writes reports/phase2_checks.txt. Needs: pip install -r requirements.txt  (Python 3.11 or newer)
Add each new Phase 2 notebook to NOTEBOOKS as you build it.
"""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ["04_attendance_anomaly", "06_payroll_anomaly", "07_explain_flags", "09_intent_classifier"]


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def main():
    t0, lines = time.time(), []
    (ROOT / "reports").mkdir(exist_ok=True)
    for nb in NOTEBOOKS:
        t = time.time()
        r = run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", f"{nb}.ipynb"], ROOT / "notebooks")
        ok = r.returncode == 0
        lines.append(f"notebook {nb:32s} {'OK' if ok else 'FAILED'}  {time.time() - t:5.1f}s")
        if not ok:
            print(r.stderr[-1500:])
            break
    t = time.time()
    r = run([sys.executable, "export_models.py"], ROOT)
    lines.append(f"export_models.py{' ' * 17}{'OK' if r.returncode == 0 else 'FAILED'}  {time.time() - t:5.1f}s")
    if r.returncode != 0:
        print(r.stderr[-1500:])
    r = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--color=no", "tests/"], ROOT)
    summary = [l for l in r.stdout.splitlines() if "passed" in l or "failed" in l]
    lines.append("pytest: " + (summary[-1] if summary else "no result"))
    lines.append(f"total run time: {time.time() - t0:.0f}s")
    (ROOT / "reports" / "phase2_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
