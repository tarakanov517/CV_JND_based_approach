from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_LABELS = {
    "rgb": "RGB (baseline)",
    "k5": "Quantile 5xK",
}

MODEL_STYLES = {
    "rgb": ("#1f77b4", "--", "s"),
    "k5": ("#2ca02c", "-", "o"),
}


def _extract_curve(rows: list[dict], clean_scenario: str, attack_scenario: str, attack_name: str):
    pts = {}
    for r in rows:
        if r["scenario"] == clean_scenario:
            pts[0.0] = float(r["accuracy"]) * 100.0
        elif r["scenario"] == attack_scenario and r["attack"] == attack_name:
            pts[float(r["eps_255"])] = float(r["accuracy"]) * 100.0
    if not pts:
        return [], []
    xs = sorted(pts.keys())
    ys = [pts[x] for x in xs]
    return xs, ys


def plot_single_model_curves(rows: list[dict], out_path: Path, model_name: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    fig.suptitle(f"ResNet-50 Accuracy vs epsilon ({model_name})", fontsize=13)

    for ax, atk in zip(axes, ["fgsm", "pgd"]):
        for label, clean_sc, atk_sc, col, ls in [
            ("RGB white-box", "rgb_clean", "rgb_whitebox", "#1f77b4", "--"),
            (f"{model_name} transfer (from RGB)", "k5_clean", "transfer_rgb_to_k5", "#2ca02c", "-"),
            (f"{model_name} white-box (BPDA)", "k5_clean", "k5_bpda_whitebox", "#d62728", "-"),
        ]:
            xs, ys = _extract_curve(rows, clean_sc, atk_sc, atk)
            if xs:
                ax.plot(xs, ys, marker="o", linewidth=2.0, color=col, linestyle=ls, label=label)
        ax.set_title(atk.upper())
        ax.set_xlabel("epsilon (/255)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_all_models_summary(eval_root: Path, out_path: Path | None = None):
    eval_root = Path(eval_root)
    if out_path is None:
        out_path = eval_root / "all_models_summary.png"

    per_model = {}
    rgb_rows = None
    for sub in sorted(eval_root.iterdir()):
        if not sub.is_dir():
            continue
        json_path = sub / "eval_results.json"
        if not json_path.exists():
            continue
        with open(json_path, encoding="utf-8") as f:
            rows = json.load(f)
        per_model[sub.name] = rows
        if rgb_rows is None and any(r["scenario"] == "rgb_clean" for r in rows):
            rgb_rows = rows

    if not per_model and rgb_rows is None:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    fig.suptitle("ImageNet-100 ResNet-50 (Quantile 5xK) | Clean & Adversarial Accuracy vs epsilon", fontsize=14)

    panels = [
        (axes[0, 0], "White-box: FGSM", "fgsm", "k5_bpda_whitebox"),
        (axes[0, 1], "White-box: PGD", "pgd", "k5_bpda_whitebox"),
        (axes[1, 0], "Transfer (from RGB): FGSM", "fgsm", "transfer_rgb_to_k5"),
        (axes[1, 1], "Transfer (from RGB): PGD", "pgd", "transfer_rgb_to_k5"),
    ]

    for ax, title, atk, jnd_scenario in panels:
        if rgb_rows is not None:
            xs, ys = _extract_curve(rgb_rows, "rgb_clean", "rgb_whitebox", atk)
            if xs:
                col, ls, mk = MODEL_STYLES["rgb"]
                ax.plot(xs, ys, marker=mk, linewidth=2.2, linestyle=ls, color=col, label=MODEL_LABELS["rgb"])

        for name, rows in sorted(per_model.items()):
            xs, ys = _extract_curve(rows, "k5_clean", jnd_scenario, atk)
            if xs:
                col, ls, mk = MODEL_STYLES.get(name, ("#d62728", "-", "o"))
                ax.plot(xs, ys, marker=mk, linewidth=2.2, linestyle=ls, color=col, label=MODEL_LABELS.get(name, name))

        ax.set_title(title)
        ax.set_xlabel("epsilon (/255)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
