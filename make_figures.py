import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import utils
import bilinear

OUT = "figures"
SEEDS_JSON = "experiements/seeds/seeds_results.json"
BASELINE_JSON = "experiements/baseline/baseline_results.json"
ABLATIONS = "experiements/ablations"
SEEDS = [0, 1, 2]
SPLITS = ["train", "id_val", "val", "test"]

BASE_COLOR = "#f47230"
BIL_COLOR = "#257de0"
TEXT_GRAY = "#666666"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})

def load_json(path):
    with open(path) as f:
        return json.load(f)

def per_seed(results, split, metric):
    return [results["per_seed"][str(s)][split][metric] for s in SEEDS]

def mean_sd(values):
    return float(np.mean(values)), float(np.std(values, ddof=1))

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"))
    plt.close(fig)
    print(f"Saved {OUT}/{name}.png")

def fig_gap(bil, base):
    splits = ["train", "id_val", "test"]
    labels = ["Train", "Train-dev\n(seen hospitals)", "Test\n(unseen hospital)"]
    x = np.arange(len(splits))

    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    for res, name, color, dx, va, dy in [(base, "Linear probe", BASE_COLOR, -0.06, "top", -7),
                                         (bil, "Bilinear", BIL_COLOR, 0.06, "bottom", 7)]:
        stats_ = [mean_sd(per_seed(res, s, "accuracy")) for s in splits]
        means = [100 * m for m, _ in stats_]
        sds = [100 * s for _, s in stats_]
        ax.errorbar(x + dx, means, yerr=sds, color=color, lw=1.5, marker="o", ms=5,
                    capsize=2, elinewidth=0.8, label=name)
        for xi, m in zip(x + dx, means):
            ax.annotate(f"{m:.1f}", (xi, m), textcoords="offset points", xytext=(0, dy),
                        ha="center", va=va, fontsize=7, color=TEXT_GRAY)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(85, 99)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "fig_gap")

def fig_ablations():
    k_res = load_json(os.path.join(ABLATIONS, "k_anchors.json"))
    emb_res = load_json(os.path.join(ABLATIONS, "embed_dim.json"))
    dist_res = load_json(os.path.join(ABLATIONS, "in_dist.json"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    ax = axes[0]
    ks = sorted(int(k) for k in k_res)
    acc = [100 * k_res[str(k)]["test"]["accuracy"] for k in ks]
    secs = [k_res[str(k)]["test_inference_sec"] for k in ks]
    ax.plot(ks, acc, "-o", color=BIL_COLOR, lw=1.5, ms=4.5)
    for k, a, s in zip(ks, acc, secs):
        ax.annotate(f"{s:.1f}s", (k, a), textcoords="offset points", xytext=(0, -12),
                    ha="center", fontsize=6.5, color=TEXT_GRAY)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlim(0.7, 46)
    ax.set_xlabel("Test-time anchors $k$")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("(a) Number of anchors", loc="left")
    ax = axes[1]
    ds = sorted(int(d) for d in emb_res)
    acc = [100 * emb_res[str(d)]["test"]["accuracy"] for d in ds]
    ax.plot(ds, acc, "-o", color=BIL_COLOR, lw=1.5, ms=4.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds, [str(d) for d in ds])
    ax.minorticks_off()
    ax.set_xlim(11, 370)
    ax.set_xlabel("Embedding dimension $d$")
    ax.set_title("(b) Embedding size", loc="left")
    ax = axes[2]
    names = {"2": "Same", "1": "Any", "3": "Different"}
    order = ["2", "1", "3"]
    acc = [100 * dist_res[o]["test"]["accuracy"] for o in order]
    ax.plot(range(3), acc, "o", color=BIL_COLOR, ms=5)
    for i, a in enumerate(acc):
        ax.annotate(f"{a:.1f}", (i, a), textcoords="offset points", xytext=(0, 6),
                    ha="center", va="bottom", fontsize=7, color=TEXT_GRAY)
    ax.set_xticks(range(3), [names[o] for o in order])
    ax.set_xlim(-0.5, 2.5)
    ax.set_xlabel("Training-anchor hospital")
    ax.set_title("(c) Anchor source", loc="left")

    axes[0].set_ylim(87.3, 89.9)
    fig.tight_layout()
    save(fig, "fig_ablations")

def compute_predictions():
    data = bilinear.load_data()
    X_train = data["train"][0]
    X_test, y_test = data["test"]

    params = utils.Params("experiements/optimal_params.json")
    bil_model = bilinear.BilinearHead(params.hidden_dim, params.embed_dim, params.dropout).to(bilinear.DEVICE)
    utils.load_checkpoint("experiements/seeds/seed_0/best.pth.tar", bil_model)
    anchors = bilinear.sample_anchors(X_train, params.num_anchors, seed=0)
    bil_probs = bilinear.predict_proba(bil_model, X_test, anchors)

    base_model = nn.Linear(2048, 1).to(bilinear.DEVICE)
    utils.load_checkpoint("experiements/baseline/seed_0/best.pth.tar", base_model)
    base_model.eval()
    with torch.no_grad():
        base_probs = torch.sigmoid(base_model(X_test).squeeze(1))

    return {"y": y_test.cpu().numpy(), "bilinear": bil_probs.cpu().numpy(), "baseline": base_probs.cpu().numpy()}


def fig_qualitative(preds, n_per_group=5):
    from wilds import get_dataset
    dataset = get_dataset("camelyon17", root_dir=os.path.expanduser("~/data"))
    test_indices = dataset.get_subset("test").indices

    y = preds["y"]
    base_pred = preds["baseline"] > 0.5
    bil_pred = preds["bilinear"] > 0.5
    groups = [
        ("Tumor missed by linear probe,\ncaught by bilinear", (y == 1) & ~base_pred & bil_pred),
        ("Normal tissue,\nboth correct", (y == 0) & ~base_pred & ~bil_pred),
        ("Both wrong", (base_pred != (y == 1)) & (bil_pred != (y == 1))),
    ]

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(groups), n_per_group, figsize=(1.15 * n_per_group, 1.45 * len(groups)))
    for row, (title, mask) in enumerate(groups):
        candidates = np.where(mask)[0]
        chosen = rng.choice(candidates, size=min(n_per_group, len(candidates)), replace=False)
        for col in range(n_per_group):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(chosen):
                continue
            i = chosen[col]
            ax.imshow(dataset.get_input(test_indices[i]))
            label = "tumor" if y[i] == 1 else "normal"
            ax.set_title(f"{label}\nLP {preds['baseline'][i]:.2f} | BT {preds['bilinear'][i]:.2f}",
                         fontsize=6, color=TEXT_GRAY)
        axes[row, 0].text(-0.15, 0.5, title, transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_qualitative")
    print("   Group sizes: " + ", ".join(f"{t.splitlines()[0]} {int(m.sum())}" for t, m in groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-qualitative", action="store_true",
                        help="skip the example patches (they need the features and dataset)")
    args = parser.parse_args()

    fig_gap(load_json(SEEDS_JSON), load_json(BASELINE_JSON))
    fig_ablations()
    if not args.no_qualitative:
        fig_qualitative(compute_predictions())
