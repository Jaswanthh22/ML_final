"""Draw architecture.png."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(13, 5.2)); ax.set(xlim=(0, 130), ylim=(0, 52)); ax.axis("off")
def box(x, y, w, h, title, body, color="#eaf1fb"):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, ec="#1b64be", lw=1.4))
    ax.text(x + w/2, y + h - 2.6, title, ha="center", va="top", weight="bold", fontsize=10)
    ax.text(x + w/2, y + h - 6.4, body, ha="center", va="top", fontsize=8.6, linespacing=1.45)
def arrow(a, b, label="", dy=1.2):
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": "#333", "lw": 1.5})
    ax.text((a[0]+b[0])/2, (a[1]+b[1])/2 + dy, label, ha="center", fontsize=8.2)
ax.text(1, 49, "TRAINING (once, offline)", weight="bold", color="#666"); ax.text(1, 21.5, "SERVING (every claim)", weight="bold", color="#666")
box(1, 28, 22, 18, "Dataset", "fraud_oracle.csv\n15,420 claims\n6% fraud")
box(33, 28, 30, 18, "Jupyter notebook", "clean, EDA, features\nCV, tuning, ensembles\nselection, test once")
box(73, 28, 30, 18, "model_pipeline.joblib", "FeatureBuilder\nimpute, scale, one-hot\nGradient Boosting", "#fdeee6")
box(108, 28, 21, 18, "metadata.json", "threshold, metrics\nallowed values", "#fdeee6")
box(1, 2, 22, 17, "Investigator", "enters a claim\nmakes the decision")
box(33, 2, 30, 17, "Browser UI", "dashboard, form\nresult and reasons")
box(73, 2, 30, 17, "FastAPI", "validate, score,\nexplain")
arrow((23, 37), (33, 37)); arrow((63, 37), (73, 37), "joblib.dump"); arrow((88, 28), (88, 19)); ax.text(89, 23, "joblib.load, once at start-up", fontsize=8.2, va="center"); arrow((117, 28), (103, 16))
arrow((23, 12), (33, 12)); arrow((33, 7), (23, 7)); arrow((63, 13), (73, 13), "POST /predict"); arrow((73, 7), (63, 7), "JSON")
fig.savefig(Path(__file__).resolve().parents[1] / "architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
