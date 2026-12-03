"""Draw pipeline.png: the machine learning pipeline, from raw data to decision."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
BLUE, ORANGE, INK, MUTED = "#1b64be", "#c8501c", "#1b2430", "#5b6673"
BLUE_BG, ORANGE_BG, PANEL = "#eaf1fb", "#fdeee6", "#f6f7f9"

fig, ax = plt.subplots(figsize=(19.2, 11.2))
ax.set(xlim=(0, 192), ylim=(0, 112)); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, h, title, body, hot=False):
    edge, bg = (ORANGE, ORANGE_BG) if hot else (BLUE, BLUE_BG)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=bg, ec=edge, lw=1.6, zorder=3))
    ax.text(x + w/2, y + h - 2.2, title, ha="center", va="top", weight="bold", fontsize=13, color=edge, zorder=4)
    ax.text(x + w/2, y + (h - 3.6)/2, body, ha="center", va="center", fontsize=11.5, color=INK, linespacing=1.45, zorder=4)


def arrow(*pts, color=INK, ls="-"):
    """Straight or elbowed arrow through the given points."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=1.8, ls=ls, solid_joinstyle="miter", zorder=2)
    ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=16), zorder=2)


def label(x, y, s, color=MUTED, ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=11, color=color, zorder=5)


def heading(y, s, note):
    t = ax.text(5, y, s, weight="bold", fontsize=14, color=INK, va="center")
    ax.annotate(note, (1, 0.5), xycoords=t, xytext=(10, 0), textcoords="offset points", fontsize=12, color=MUTED, va="center")


ax.text(5, 107, "ClaimGuard: machine learning pipeline", weight="bold", fontsize=23, color=INK, va="center")

# --- Training: six columns, two rows ---------------------------------------
W, H, R1, R2 = 26, 18, 74, 48
X = [5 + i * 31.2 for i in range(6)]
heading(100.5, "TRAINING", "offline, random_state = 42")

row1 = [("1  Load data", "fraud_oracle.csv\n15,420 claims\n6% fraud"),
        ("2  Clean", "drop duplicates and\n1 invalid date row\n15,419 claims left"),
        ("3  Lock test set", "stratified 80 / 20 split\nbefore any exploration"),
        ("4  Explore and design", "EDA, feature selection,\n4 engineered features\n(development data only)"),
        ("5  Split development", "train 9,868\nvalidation 2,467")]
row2 = [("6  Compare models", "2 baselines, 6 algorithms\nstratified 5-fold CV\nmetric: PR-AUC"),
        ("7  Tune and combine", "RandomizedSearchCV\non RF and GB, then\nsoft voting, stacking"),
        ("8  Select model", "one-standard-error rule\ntuned Gradient Boosting\nCV PR-AUC 0.226"),
        ("9  Set threshold", "out-of-fold scores\nmissed fraud costs 10×\nthreshold 0.07"),
        ("10  Refit and export", "train + validation\n12,335 claims")]
for x, (t, b) in zip(X, row1): box(x, R1, W, H, t, b)
for x, (t, b) in zip(X, row2): box(x, R2, W, H, t, b)
box(X[5], R1, W, H, "Locked test set", "3,084 claims\n185 frauds\nnot used until step 11", hot=True)
box(X[5], R2, W, H, "11  Test once", "PR-AUC 0.225\nROC-AUC 0.826\n83% of fraud found by\nreviewing 36.5% of claims", hot=True)

for i in range(4):
    arrow((X[i] + W, R1 + H/2), (X[i+1], R1 + H/2))
for i in range(5):
    arrow((X[i] + W, R2 + H/2), (X[i+1], R2 + H/2))
arrow((X[2] + W/2, R1 + H), (X[2] + W/2, 96), (X[5] + W/2, 96), (X[5] + W/2, R1 + H), color=ORANGE, ls="--")
label((X[3] + X[4] + W)/2, 98, "20% held out", ORANGE)
arrow((X[5] + W/2, R1), (X[5] + W/2, R2 + H), color=ORANGE, ls="--")
arrow((X[4] + W/2, R1), (X[4] + W/2, 70), (X[0] + W/2, 70), (X[0] + W/2, R2 + H))
label(X[2] + W/2, 71.6, "train: fit, CV, tuning, selection     |     validation: independent check")

# --- The saved pipeline -----------------------------------------------------
arrow((X[4] + W/2, R2), (X[4] + W/2, 41))
label(X[4] + W/2 + 2, 44.6, "joblib.dump", ha="left")
heading(44, "SCORING", "every new claim passes through the same saved pipeline")
PX, PW = 34, 117.5
ax.add_patch(FancyBboxPatch((PX, 4), PW, 37, boxstyle="round,pad=0,rounding_size=1.5", fc=PANEL, ec="#9aa5b1", lw=1.4, ls=(0, (5, 3)), zorder=1))
ax.text(PX + 3, 38, "model_pipeline.joblib", weight="bold", fontsize=13, color=INK, va="center")

M = 20.5                                                    # centre line
box(5, M - 9, 22, 18, "Raw claim", "25 columns\n3 numeric, 17 categorical,\n5 calendar")
box(38, M - 9, 24, 18, "FeatureBuilder", "Age 0 → missing\nderive 4 features\n25 → 24 columns")
box(73, 22, 35, 13, "Numeric: 7", "median impute → standard scale")
box(73, 6, 35, 13, "Categorical: 17", "most-frequent impute → one-hot\n(under 10 rows pooled)")
box(119, M - 9, 28, 18, "Gradient Boosting", "87 encoded columns in\n334 trees, depth 4\nlearning rate 0.032\nsubsample 0.70")
box(161, 22, 26, 13, "Review recommended", "probability ≥ 0.07")
box(161, 6, 26, 13, "No review needed", "probability < 0.07")

arrow((27, M), (38, M))
for y in (28.5, 12.5):
    arrow((62, M), (67.5, M), (67.5, y), (73, y))
    ax.plot([108, 113.5, 113.5], [y, y, M], color=INK, lw=1.8, zorder=2)
    arrow((147, M), (155.5, M), (155.5, y), (161, y))
arrow((113.5, M), (119, M))
label(161 + 13, 2.8, "An investigator makes every decision")

fig.savefig(Path(__file__).resolve().parents[1] / "pipeline.png", dpi=160, facecolor="white")
