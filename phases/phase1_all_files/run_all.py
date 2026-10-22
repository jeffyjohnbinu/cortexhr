"""Run Phase 1 from scratch: tests, then every notebook in order, then write reports/phase1_checks.txt.

    python run_all.py
Needs: pip install -r requirements.txt   (Python 3.11 or newer)
"""
import subprocess, sys, time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ["01_data_audit", "02_feature_pipeline", "02_baselines", "03_metrics_and_risk_bands",
             "04_attendance_anomaly", "05_mini_challenge_baseline"]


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
            print(r.stderr[-1500:]); break
    r = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--color=no", "tests/"], ROOT)
    summary = [l for l in r.stdout.splitlines() if "passed" in l or "failed" in l]
    lines.append("pytest: " + (summary[-1] if summary else "no result"))
    R = ROOT / "reports"
    try:
        a = pd.read_csv(R / "audit_table.csv")
        lines.append(f"task1 audit problems listed: {len(a)}")
        b = pd.read_csv(R / "task3_benchmark_comparison.csv").set_index("model")
        for m, row in b.iterrows():
            lines.append(f"task3 {m}: ROC-AUC {row['my ROC-AUC']} (benchmark {row['benchmark ROC-AUC']})")
        bt = pd.read_csv(R / "task4_risk_band_table.csv").set_index("risk_band")
        for k, row in bt.iterrows():
            lines.append(f"task4 {k}: {int(row.people)} people, leaver rate {row.leaver_rate:.1%}, share of leavers {row.share_of_all_leavers:.1%}")
        m5 = pd.read_csv(R / "task5_metrics.csv", index_col=0)
        for k, row in m5.iterrows():
            lines.append(f"task5 {k}: precision {row.precision}, recall {row.recall}")
    except Exception as e:  # report what failed instead of hiding it
        lines.append(f"could not read results: {e}")
    lines.append(f"total run time: {time.time() - t0:.0f}s")
    text = "\n".join(lines)
    (R / "phase1_checks.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
