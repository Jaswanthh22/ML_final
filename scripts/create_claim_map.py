"""Build the 3D claim map used by the web app and the report.

Each claim is turned into the exact columns the model sees (saved pipeline,
minus the classifier), then projected to 3 dimensions with PCA.

* PCA is fitted on development rows only, the same rows the model learnt
  from, so the locked test set does not shape the projection.
* The points drawn are the test claims, coloured by the saved model's score.
* The projection itself (mean + components) is saved, so the API can place a
  newly scored claim on the same map.

Run after training:  python scripts/create_claim_map.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ml_pipeline as mp  # noqa: E402

MAP_PATH = ROOT / "models" / "claim_map.json"
FIGURE_PATH = ROOT / "reports" / "figures" / "19_claim_map_3d.png"


def axis_label(component: np.ndarray, names: list[str]) -> str:
    """Name an axis after the two inputs that load on it most strongly."""
    top = np.argsort(-np.abs(component))[:2]
    return " / ".join(names[i].split("__", 1)[-1].replace("_", " ") for i in top)


def main() -> None:
    pipeline = joblib.load(mp.MODEL_PATH)
    meta = json.loads(mp.METADATA_PATH.read_text())
    threshold = float(meta["threshold"])

    # Same split as the notebook (section 8).
    df = mp.clean(mp.load_raw())
    dev, test = train_test_split(df, test_size=0.20, stratify=df[mp.TARGET], random_state=mp.RANDOM_STATE)

    encode = pipeline[:-1]
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    pca = PCA(n_components=3, random_state=mp.RANDOM_STATE).fit(encode.transform(dev[mp.RAW_FEATURES]))

    coords = pca.transform(encode.transform(test[mp.RAW_FEATURES]))
    scores = mp.score_claims(pipeline, test[mp.RAW_FEATURES])
    actual = test[mp.TARGET].to_numpy()
    axes = [axis_label(c, names) for c in pca.components_]
    explained = pca.explained_variance_ratio_

    MAP_PATH.write_text(json.dumps({
        "description": "Test claims in 3D. PCA of the model's encoded inputs, fitted on development rows.",
        "threshold": threshold,
        "axes": axes,
        "explained_variance": [round(float(v), 4) for v in explained],
        "projection": {"mean": pca.mean_.round(6).tolist(), "components": pca.components_.round(6).tolist()},
        # [x, y, z, model score, actual outcome, flagged]. The flag is stored, not
        # recomputed from the rounded score, so counts match the confusion matrix.
        "points": [[round(float(x), 3), round(float(y), 3), round(float(z), 3), round(float(s), 4), int(a), int(s >= threshold)]
                   for (x, y, z), s, a in zip(coords, scores, actual)],
    }, separators=(",", ":")))

    # Static version for the report and notebook.
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    legit, fraud, flagged = actual == 0, actual == 1, scores >= threshold
    groups = [  # same four outcomes as the confusion matrix
        (legit & ~flagged, "Correctly passed", dict(c="#9aa7b4", s=5, alpha=0.3, marker="o")),
        (legit & flagged, "False alarm", dict(c="#f2b38f", s=7, alpha=0.5, marker="o")),
        (fraud & flagged, "Fraud caught", dict(c="#c4321a", s=30, marker="^", edgecolors="black", linewidths=0.4)),
        (fraud & ~flagged, "Fraud missed", dict(c="black", s=40, marker="x", linewidths=1.2)),
    ]
    for mask, label, style in groups:
        ax.scatter(*coords[mask].T, label=f"{label} ({mask.sum()})", **style)
    for setter, label, v in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), axes, explained):
        setter(f"{label}\n({v:.0%} of variance)", fontsize=8)
    ax.set_title("3D claim map: test claims in the model's feature space", fontsize=11)
    ax.view_init(elev=22, azim=-58)
    ax.legend(loc="upper left", fontsize=8, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)

    caught = int((flagged & fraud).sum())
    print(f"Wrote {MAP_PATH.relative_to(ROOT)} ({len(coords)} test claims, {fraud.sum()} fraud, {caught} flagged)")
    print(f"Wrote {FIGURE_PATH.relative_to(ROOT)}; variance explained by 3 axes: {explained.sum():.1%}")


if __name__ == "__main__":
    main()
