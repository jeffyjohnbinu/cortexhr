"""READ-ONLY consistency check for the Task 5-7 frozen files. It writes nothing and contains no expected numbers: every comparison is between files
and code that are on THIS machine. Run it from the project folder and paste the whole output when a Task 7 / API test fails:

    python tools/diagnose_phase2_consistency.py

It answers: which library versions are installed; whether each frozen file still matches the hash saved next to it (also after turning
Windows line endings into Unix ones); whether the Task 7 report on disk is what the current code makes from the current data (row count,
result ids, scores); whether the saved feedback files describe the 20 rows of the sample; whether the saved models use the same score range
as the code. Exit code 1 if any check fails.
"""
import hashlib
import os
import platform
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

import anomaly as A  # noqa: E402
import anomaly_results as R  # noqa: E402
import payroll_anomaly as P  # noqa: E402

DATA, REP = ROOT / "03_Data" / "csv", ROOT / "reports"
FAILS = []


def check(ok, text):
    print(("  PASS  " if ok else "  FAIL  ") + text)
    if not ok:
        FAILS.append(text)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ending(b):
    return "CRLF (Windows)" if b"\r\n" in b else "LF (Unix)"


print("== 1. environment")
print(f"  python {platform.python_version()} on {platform.system()} | pandas {pd.__version__} | numpy {np.__version__} | scikit-learn {sklearn.__version__}")

print("== 2. frozen files against the hash saved next to them")
for name in ("task6_flags_frozen", "task7_anomaly_results", "task9_test_predictions"):
    f, h = REP / f"{name}.csv", REP / f"{name}.sha256"
    if not (f.exists() and h.exists()):
        print(f"  skip  {name}: file or .sha256 missing")
        continue
    raw, want = f.read_bytes(), h.read_text().split()[0]
    check(sha(raw) == want, f"{name}.csv sha256 equals the saved hash   [line endings: {ending(raw)}]")
    if sha(raw) != want:
        as_lf = sha(raw.replace(b"\r\n", b"\n"))
        print(f"        saved {want[:16]}..  file {sha(raw)[:16]}..  file with CRLF turned into LF {as_lf[:16]}..")

print("== 3. inputs")
att, pay = pd.read_csv(DATA / "attendance_monthly_features.csv"), pd.read_csv(DATA / "payroll_monthly_features.csv")
for n in ("attendance_monthly_features", "payroll_monthly_features", "sample_anomaly_results"):
    b = (DATA / f"{n}.csv").read_bytes()
    print(f"  {n}.csv: {len(pd.read_csv(DATA / f'{n}.csv'))} rows, sha256 {sha(b)[:16]}.., line endings {ending(b)}")

print("== 4. the Task 7 report on disk against what the current code makes from the current data")
att_det, pay_det = A.AttendanceDetector().fit(att), P.PayrollDetector().fit(pay)
mine = R.build_anomaly_results(att, pay, att_det, pay_det, scored_at="2026-10-27 00:00:00")
disk = pd.read_csv(REP / "task7_anomaly_results.csv")
print(f"  rows on disk {len(disk)} | rows the code makes now {len(mine)} | flagged attendance/payroll now: {(mine.source_dataset == R.ATT_SOURCE).sum()}/{(mine.source_dataset == R.PAY_SOURCE).sum()}")
check(len(disk) == len(mine), "same number of rows")
check(list(disk.columns) == list(mine.columns), "same columns in the same order")
common = set(disk.record_id) & set(mine.record_id)
print(f"  flagged records only on disk: {len(set(disk.record_id) - set(mine.record_id))} | only in the code's output: {len(set(mine.record_id) - set(disk.record_id))}")
check(set(disk.record_id) == set(mine.record_id), "the same records are flagged")
m = disk.merge(mine, on="record_id", suffixes=("_disk", "_now"))
for col in ("result_id", "reason_code", "anomaly_score", "money_at_risk", "reason_text"):
    a, b = m[col + "_disk"].fillna(-1).astype(str), m[col + "_now"].fillna(-1).astype(str)
    check(bool((a == b).all()), f"{col} identical for the {len(m)} records both have" + ("" if (a == b).all() else f"  ({int((a != b).sum())} differ)"))
bad = m[m.anomaly_score_disk != m.anomaly_score_now]
if len(bad):
    print("  first score differences (disk vs now):")
    print(bad[["record_id", "reason_code_disk", "anomaly_score_disk", "anomaly_score_now"]].head(5).to_string(index=False))

print("== 5. saved feedback against the 20-row sample")
sample_disk = pd.read_csv(REP / "task7_twenty_row_sample.csv")
sample_now = R.twenty_row_sample(mine)
print(f"  sample on disk ids {sample_disk.result_id.tolist()[:4]}.. | sample the code makes now {sample_now.result_id.tolist()[:4]}..")
check(list(sample_disk.result_id) == list(sample_now.result_id), "twenty_row_sample.csv on disk equals the sample the code makes now")
for n in ("task7_reader_feedback", "task7_friend_feedback", "task7_reader_feedback_v2"):
    fb = pd.read_csv(REP / f"{n}.csv")
    print(f"  {n}.csv ids in common with the sample on disk: {len(set(fb.result_id) & set(sample_disk.result_id))}/20 | with the sample made now: {len(set(fb.result_id) & set(sample_now.result_id))}/20")
    check(list(fb.result_id) == list(sample_disk.result_id), f"{n}.csv has the ids of the sample on disk, in order")

print("== 6. saved models against the code")
mdir = Path(os.environ.get("CORTEXHR_MODELS_DIR") or ROOT / "models")
try:
    import joblib
    import json
    man = json.loads((mdir / "manifest.json").read_text())
    lib = man.get("libraries", {})
    print(f"  models in {mdir} were saved with {lib}")
    check(lib.get("scikit-learn") == sklearn.__version__ and lib.get("pandas") == pd.__version__ and lib.get("numpy") == np.__version__, "installed pandas / numpy / scikit-learn equal the versions the models were saved with (if not: run python export_models.py)")
    saved = joblib.load(mdir / "payroll_detector.joblib")
    ref_now = (float(pay_det.score(pay)["model_score"].min()), float(pay_det.score(pay)["model_score"].max()))
    print(f"  payroll score range saved {tuple(round(float(x), 6) for x in saved['ref'])} | made now {tuple(round(x, 6) for x in ref_now)}")
    check(bool(np.allclose(saved["ref"], ref_now)), "saved payroll score range equals the one the current code makes (a different range gives different anomaly_score values)")
except Exception as e:                                       # noqa: BLE001
    check(False, f"could not check the saved models: {type(e).__name__}: {str(e)[:150]}")

print()
print("RESULT:", "all checks passed" if not FAILS else f"{len(FAILS)} check(s) failed")
sys.exit(1 if FAILS else 0)
