"""Task 20: draws docs/architecture.png (one picture of the whole project). python tools/make_architecture.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.png"


def box(ax, x, y, w, h, title, lines=(), fc="#eef3fb", ec="#33507a", tc="#10233f"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=tc)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.68 - i * 0.30, ln, ha="center", va="top", fontsize=7.6, color="#222")


def arrow(ax, a, b, text="", dashed=False):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#444", ls="--" if dashed else "-"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, ha="center", fontsize=7, color="#444", bbox=dict(fc="white", ec="none", pad=0.6))


fig, ax = plt.subplots(figsize=(15, 8.6))
ax.set_xlim(0, 15); ax.set_ylim(0, 8.6); ax.axis("off")
ax.text(7.5, 8.35, "CortexHR: from raw HR data to a monitored AI service (v1.0.0)", ha="center", fontsize=13, fontweight="bold", color="#10233f")

# column 1: data
box(ax, 0.2, 5.2, 3.0, 2.7, "DATA (03_Data/csv)", ["attrition, salary, resumes", "attendance, payroll (monthly)", "chatbot training + FAQ", "headcount history + events", "synthetic practice data"])
box(ax, 0.2, 2.9, 3.0, 1.9, "VALIDATION VAULT", ["hidden labels, gender, age,", "college tier", "TEST ONLY: never a model input"], fc="#fdf1e3", ec="#a35a00", tc="#5a3000")
box(ax, 0.2, 0.5, 3.0, 2.0, "CODE + TESTS", ["features.py (Task 2 pipeline)", "one module per model", "881 tests, notebook 16", "GitHub repository, tag v1.0.0"], fc="#f1f1f1", ec="#666", tc="#222")

# column 2: models
box(ax, 4.2, 4.5, 3.6, 3.4, "6 MODEL CATEGORIES, 7 VERSIONS (models/)", ["2 detectors: attendance + payroll (IsolationForest + rules)", "chatbot intent classifier (TF-IDF + logistic regression)", "resume ranker resume-rank-v1 (skills + similarity)", "attrition-v2 (LightGBM, calibrated) + SHAP reasons", "payband-v1 (linear, range low/mid/high)", "headcount-flow-v1 (forecast, 80% range)"], fc="#e8f5ea", ec="#2d6a3a", tc="#143d1e")
box(ax, 4.2, 2.2, 3.6, 1.9, "RELEASE MANIFEST", ["sha256 of every model file + data file", "library versions pinned", "service refuses a changed file"], fc="#f1f1f1", ec="#666", tc="#222")
box(ax, 4.2, 0.5, 3.6, 1.4, "MONITOR (monitor.py)", ["PSI drift, twin resumes, pay gap", "GitHub Actions every Monday", "writes latest_status.json"], fc="#fff6d9", ec="#8a6d00", tc="#4d3c00")

# column 3: API
box(ax, 8.8, 3.5, 3.0, 4.4, "ONE LIVE API (Render)", ["FastAPI, /v1, one container", "models loaded once at start-up", "X-API-Key on personal-data calls", "/anomaly  /attrition/risk  /chat", "/resumes/rank  /pay/recommend", "/forecast  /monitoring  /health", "mock HR service inside (loopback)"], fc="#e6e9fb", ec="#3b3f9a", tc="#1a1c52")
box(ax, 8.8, 0.5, 3.0, 2.6, "INSIGHTS CONSOLE (Render)", ["Streamlit, 5 tabs", "calls the API only", "label: AI-generated, for human review", "friendly errors, access code"], fc="#f7e8f7", ec="#7a2d7a", tc="#401540")

# column 4: people
box(ax, 12.4, 5.0, 2.4, 2.9, "PEOPLE", ["HR manager, payroll clerk", "recruiter, employee", "finance (forecast)", "a human always decides"], fc="#fff", ec="#444", tc="#111")
box(ax, 12.4, 0.5, 2.4, 2.6, "DOCUMENTS", ["7 model cards", "RELEASE_NOTES.md", "final evaluation", "monitoring report"], fc="#f1f1f1", ec="#666", tc="#222")

arrow(ax, (3.2, 6.5), (4.2, 6.5), "train")
arrow(ax, (3.2, 3.8), (4.2, 5.2), "test only", dashed=True)
arrow(ax, (7.8, 6.2), (8.8, 6.2), "load once")
arrow(ax, (6.0, 4.5), (6.0, 4.1), "")
arrow(ax, (7.8, 3.0), (8.8, 4.2), "verify")
arrow(ax, (10.3, 3.5), (10.3, 3.1), "HTTPS")
arrow(ax, (11.8, 1.8), (12.4, 4.8), "use")
arrow(ax, (11.8, 6.4), (12.4, 6.4), "answers")
arrow(ax, (7.8, 1.2), (8.8, 3.8), "status", dashed=True)
arrow(ax, (6.0, 1.9), (6.0, 2.2), "")
fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=130)
print("wrote", OUT)
