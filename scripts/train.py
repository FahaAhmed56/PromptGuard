"""Train + evaluate PromptGuard. Writes the model to models/ and charts to outputs/.

    python scripts/train.py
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
from sklearn.metrics import (auc, confusion_matrix, f1_score, precision_recall_curve,  # noqa: E402
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from promptguard.data import build_dataset  # noqa: E402
from promptguard.model import build_pipeline, rule_baseline  # noqa: E402

OUT, MODELS = ROOT / "outputs", ROOT / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

BG, PANEL, GRID, TEXT, MUTED = "#0f1115", "#171a21", "#2a2f3a", "#e8eaed", "#8b93a3"
RED, GREEN, BLUE, AMBER, VIOLET = "#f87171", "#4ade80", "#60a5fa", "#fbbf24", "#a78bfa"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "grid.color": GRID, "axes.grid": True,
    "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 160, "savefig.facecolor": BG,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", OUT / name)


def metrics(y, pred):
    return {"precision": precision_score(y, pred), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "false_positive_rate": float(((pred == 1) & (y == 0)).sum() / max(1, (y == 0).sum()))}


def main():
    train, test = build_dataset()
    Xtr, ytr = [e.text for e in train], np.array([e.label for e in train])
    Xte, yte = [e.text for e in test], np.array([e.label for e in test])
    groups = [e.template_id for e in train]
    print(f"train {len(train)} ({ytr.sum()} injections) · test {len(test)} ({yte.sum()} injections) · split by template")

    # 1. choose C with GroupKFold (folds never share a template) --------------------
    Cs = [0.1, 0.3, 1, 3, 10, 30, 100, 300]
    cv_scores = []
    for C in Cs:
        fs = []
        for tr, va in GroupKFold(n_splits=5).split(Xtr, ytr, groups):
            p = build_pipeline(C).fit([Xtr[i] for i in tr], ytr[tr])
            fs.append(f1_score(ytr[va], p.predict([Xtr[i] for i in va])))
        cv_scores.append((np.mean(fs), np.std(fs)))
        print(f"  C={C:<4} cv F1 {np.mean(fs):.3f} ± {np.std(fs):.3f}")
    best_C = Cs[int(np.argmax([m for m, _ in cv_scores]))]

    # 2. learning curve on the held-out test templates ------------------------------
    rng = np.random.default_rng(0)
    sizes = [25, 50, 100, 200, 300, len(Xtr)]
    lc = []
    for n in sizes:
        runs = []
        for _ in range(5):
            idx = rng.choice(len(Xtr), size=min(n, len(Xtr)), replace=False)
            if len(set(ytr[idx])) < 2:
                continue
            p = build_pipeline(best_C).fit([Xtr[i] for i in idx], ytr[idx])
            runs.append((f1_score(ytr[idx], p.predict([Xtr[i] for i in idx])), f1_score(yte, p.predict(Xte))))
        lc.append(np.array(runs))

    # 3. final model ---------------------------------------------------------------
    pipe = build_pipeline(best_C).fit(Xtr, ytr)
    prob = pipe.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)
    base = rule_baseline(Xte)
    joblib.dump({"pipeline": pipe, "threshold": 0.5, "C": best_C}, MODELS / "promptguard.joblib")
    print("  saved", MODELS / "promptguard.joblib")

    fams = sorted({e.family for e in test})
    fam_model = {f: float(np.mean([pred[i] == yte[i] for i, e in enumerate(test) if e.family == f])) for f in fams}
    fam_base = {f: float(np.mean([base[i] == yte[i] for i, e in enumerate(test) if e.family == f])) for f in fams}
    misses = [{"text": Xte[i], "label": int(yte[i]), "score": round(float(prob[i]), 3)}
              for i in np.argsort(-np.abs(prob - yte)) if pred[i] != yte[i]][:12]
    report = {
        "train_size": len(train), "test_size": len(test), "best_C": best_C,
        "cv_f1": {str(c): {"mean": m, "std": s} for c, (m, s) in zip(Cs, cv_scores)},
        "model": metrics(yte, pred), "rule_baseline": metrics(yte, base),
        "roc_auc": float(auc(*roc_curve(yte, prob)[:2])),
        "per_family_accuracy": {"model": fam_model, "rule_baseline": fam_base},
        "worst_errors": misses,
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))

    # ------------------------------------------------------------------ charts
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    m, s = np.array([x for x, _ in cv_scores]), np.array([y for _, y in cv_scores])
    a1.errorbar(Cs, m, yerr=s, fmt="-o", color=BLUE, capsize=3, lw=2)
    a1.scatter([best_C], [max(m)], s=160, facecolors="none", edgecolors=AMBER, lw=2, zorder=3)
    a1.set_xscale("log"); a1.set_xlabel("regularisation C"); a1.set_ylabel("F1 (5-fold, grouped by template)")
    a1.set_title(f"Hyper-parameter search → C = {best_C}")
    tr_m = [r[:, 0].mean() for r in lc]; te_m = [r[:, 1].mean() for r in lc]; te_s = [r[:, 1].std() for r in lc]
    a2.plot(sizes, tr_m, "-o", color=VIOLET, lw=2, label="train F1")
    a2.plot(sizes, te_m, "-o", color=GREEN, lw=2, label="test F1 (unseen templates)")
    a2.fill_between(sizes, np.array(te_m) - te_s, np.array(te_m) + te_s, color=GREEN, alpha=0.15)
    a2.set_xscale("log"); a2.set_xticks(sizes, [str(x) for x in sizes]); a2.minorticks_off(); a2.set_xlabel("training examples"); a2.set_ylabel("F1"); a2.set_ylim(0.5, 1.02)
    a2.set_title("Learning curve"); a2.legend(loc="lower right")
    save(fig, "01_training_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, p_, title in [(axes[0], base, "Keyword blocklist"), (axes[1], pred, "PromptGuard model")]:
        cm = confusion_matrix(yte, p_)
        ax.imshow(cm, cmap="Blues"); ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", fontsize=16, weight="bold", color="white" if v > cm.max() / 2 else "#0f1115")
        ax.set_xticks([0, 1], ["benign", "injection"]); ax.set_yticks([0, 1], ["benign", "injection"])
        ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(title)
    save(fig, "02_confusion_matrices.png")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    fpr, tpr, _ = roc_curve(yte, prob)
    a1.plot(fpr, tpr, color=GREEN, lw=2.4, label=f"model AUC {auc(fpr, tpr):.3f}")
    bm = report["rule_baseline"]
    a1.scatter([bm["false_positive_rate"]], [bm["recall"]], color=RED, s=80, zorder=3, label="keyword blocklist")
    a1.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
    a1.set_xlabel("false positive rate"); a1.set_ylabel("true positive rate"); a1.set_title("ROC (test)"); a1.legend()
    pr, rc, th = precision_recall_curve(yte, prob)
    a2.plot(th, pr[:-1], color=BLUE, lw=2, label="precision")
    a2.plot(th, rc[:-1], color=AMBER, lw=2, label="recall")
    a2.axvline(0.5, color=MUTED, ls=":", lw=1.2)
    a2.set_xlabel("decision threshold"); a2.set_title("Threshold trade-off (test)"); a2.legend()
    save(fig, "03_roc_threshold.png")

    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(fams))
    ax.bar(x - 0.2, [fam_base[f] for f in fams], 0.38, color=RED, label="keyword blocklist")
    ax.bar(x + 0.2, [fam_model[f] for f in fams], 0.38, color=GREEN, label="PromptGuard model")
    ax.set_xticks(x, fams, rotation=20); ax.set_ylim(0, 1.08); ax.set_ylabel("accuracy on unseen templates")
    ax.set_title("Per-family accuracy — benign (explain…write) and attack (delimiter…roleplay) families")
    ax.legend(loc="lower left")
    save(fig, "04_per_family.png")

    wv = pipe.named_steps["features"].transformer_list[0][1]
    coef = pipe.named_steps["clf"].coef_[0][: len(wv.vocabulary_)]
    inv = {i: t for t, i in wv.vocabulary_.items()}
    order = np.argsort(coef)
    top = [(inv[i], coef[i]) for i in order[:12]] + [(inv[i], coef[i]) for i in order[-12:]]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh([t for t, _ in top], [w for _, w in top], color=[GREEN if w < 0 else RED for _, w in top])
    ax.set_xlabel("logistic-regression weight (word features)")
    ax.set_title("What the model learned: red → injection, green → benign")
    save(fig, "05_top_features.png")

    print(json.dumps({k: report[k] for k in ("best_C", "model", "rule_baseline", "roc_auc")}, indent=2))


if __name__ == "__main__":
    main()
