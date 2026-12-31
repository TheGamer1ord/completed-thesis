# Turn the saved runs into tables, charts and a short report.
# Example:
#   python report.py --test_set test1

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from columns import CLASS_NAMES
from run_experiments import ATTACKS, DATA_FOLDER, METHODS

ATTACK_TITLES = {"clean": "No attack", "label_flip": "Label flip",
                 "reward_poison": "Reward poison", "sign_flip": "Sign flip x5"}
METHOD_TITLES = {"fedavg": "FedAvg", "misscheck": "Miss check",
                 "fedqcheck": "FedQCheck", "fedqcheck_a": "FedQCheck (per action)"}
COLORS = ["#7f7f7f", "#e69f00", "#0072b2", "#009e73"]


def confusion(y, predictions):
    # Rows are the true class, columns are the predicted class.
    n = len(CLASS_NAMES)
    table = np.zeros((n, n))
    np.add.at(table, (y, predictions), 1)
    return table


def class_scores(table):
    correct = np.diag(table)
    precision = correct / np.maximum(table.sum(axis=0), 1)
    recall = correct / np.maximum(table.sum(axis=1), 1)
    f1 = 2 * correct / np.maximum(table.sum(axis=0) + table.sum(axis=1), 1)
    called_benign = table[:, 0] / np.maximum(table.sum(axis=1), 1)
    return {"precision": precision, "recall": recall, "f1": f1, "called_benign": called_benign}


def load_runs(folder, y, weights):
    rows, class_rows, runs = [], [], {}
    for attack in ATTACKS:
        for method in METHODS:
            name = os.path.join(folder, "runs", attack + "__" + method)
            with open(name + ".json") as f:
                run = json.load(f)
            predictions = np.load(name + ".npz")["q_values"].argmax(axis=2)

            # Average over the same last rounds that train.py uses.
            tables = [confusion(y, p) for p in predictions]
            per_class = [class_scores(t) for t in tables]
            per_class = {k: np.mean([s[k] for s in per_class], axis=0) for k in per_class[0]}

            is_attack = y != 0
            weighted_missed = [weights[is_attack & (p == 0)].sum() / weights[is_attack].sum()
                               for p in predictions]

            row = {"attack": attack, "method": method,
                   "accuracy": np.mean([np.trace(t) / t.sum() for t in tables])}
            row.update(run["scores"])
            row["weighted_missed"] = np.mean(weighted_missed)
            rows.append(row)

            for c, class_name in enumerate(CLASS_NAMES):
                item = {"attack": attack, "method": method, "class": class_name,
                        "records": int((y == c).sum())}
                for k in per_class:
                    item[k] = per_class[k][c]
                class_rows.append(item)

            run["confusion"] = tables[-1]
            runs[(attack, method)] = run
    return pd.DataFrame(rows), pd.DataFrame(class_rows), runs


def save(fig, folder, name, top=1.0):
    fig.tight_layout(rect=[0, 0, 1, top])
    fig.savefig(os.path.join(folder, "figures", name), dpi=150)
    plt.close(fig)


def bar_chart(ax, table, column, title, scale=1.0):
    x = np.arange(len(ATTACKS))
    width = 0.2

    # If one bar is far bigger than the rest, cut it off and write its value.
    ordered = np.sort(table[column].to_numpy() * scale)
    top = ordered[-1] * 1.12
    if scale != 1.0 and ordered[-1] > 3 * ordered[-2]:
        top = ordered[-2] * 1.25
    ax.set_ylim(0, top)

    for i, method in enumerate(METHODS):
        values = table[table["method"] == method][column].to_numpy() * scale
        spots = x + (i - 1.5) * width
        heights = np.where(values > top, top * 0.9, values)
        ax.bar(spots, heights, width, label=METHOD_TITLES[method], color=COLORS[i])
        for spot, value, height in zip(spots, values, heights):
            label = f"{value:.3f}" if scale == 1.0 else f"{value:.1f}"
            if value > top:
                label += " (cut off)"
            ax.text(spot, height + top * 0.01, label, ha="center", va="bottom",
                    fontsize=7, rotation=90 if scale == 1.0 else 0)
    ax.set_xticks(x, [ATTACK_TITLES[a] for a in ATTACKS])
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def plot_comparison(table, folder):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    bar_chart(axes[0, 0], table, "macro_f1", "Macro-F1 (higher is better)")
    bar_chart(axes[0, 1], table, "missed", "Missed attacks % (lower is better)", 100)
    bar_chart(axes[1, 0], table, "false_alarms", "False alarms % (lower is better)", 100)
    bar_chart(axes[1, 1], table, "missed_at_5pct_fa", "Missed attacks at 5% false alarms %", 100)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(folder, "figures", "comparison.png"), dpi=150)
    plt.close(fig)


def plot_curves(runs, folder):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, attack in zip(axes, ATTACKS):
        for i, method in enumerate(METHODS):
            curve = [r["macro_f1"] for r in runs[(attack, method)]["val_curve"]]
            ax.plot(range(1, len(curve) + 1), curve, label=METHOD_TITLES[method], color=COLORS[i])
        ax.set_title(ATTACK_TITLES[attack])
        ax.set_xlabel("Round")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation macro-F1")
    axes[0].legend()
    fig.suptitle("Validation macro-F1 during training (each panel has its own scale)")
    save(fig, folder, "training_curves.png")


def plot_confusion(runs, folder):
    fig, axes = plt.subplots(4, 4, figsize=(18, 17))
    for r, attack in enumerate(ATTACKS):
        for c, method in enumerate(METHODS):
            ax = axes[r, c]
            table = runs[(attack, method)]["confusion"]
            share = table / table.sum(axis=1, keepdims=True)
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(CLASS_NAMES)):
                for j in range(len(CLASS_NAMES)):
                    if share[i, j] >= 0.01:
                        color = "white" if share[i, j] > 0.5 else "black"
                        ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center",
                                color=color, fontsize=8)
            ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
            ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
            ax.set_title(ATTACK_TITLES[attack] + " / " + METHOD_TITLES[method])
            if c == 0:
                ax.set_ylabel("True class")
            if r == 3:
                ax.set_xlabel("Predicted class")
    fig.suptitle("Confusion matrices, % of each true class (final round)")
    save(fig, folder, "confusion_matrices.png", 0.98)


def plot_threshold(table, folder):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    x = np.arange(len(METHODS))
    for ax, attack in zip(axes, ATTACKS):
        part = table[table["attack"] == attack]
        ax.bar(x - 0.2, part["missed"] * 100, 0.4, label="Before fix", color="#d55e00")
        ax.bar(x + 0.2, part["fixed_missed"] * 100, 0.4, label="After fix", color="#0072b2")
        ax.set_xticks(x, [METHOD_TITLES[m] for m in METHODS], rotation=20, ha="right")
        ax.set_title(ATTACK_TITLES[attack])
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Missed attacks %")
    axes[0].legend()
    save(fig, folder, "threshold_fix.png")


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def pct(value):
    return "-" if pd.isna(value) else f"{100 * value:.2f}%"


def write_report(table, classes, runs, folder, test_set, num_records):
    first = runs[("clean", "fedavg")]
    text = [f"# Results on {test_set}", "",
            f"Each model was trained for {first['rounds']} rounds with 10 clients "
            f"(3 attackers in the attack runs) and seed {first['seed']}. "
            f"Scores use the {num_records:,} records in `{test_set}` and are averaged over the last 10 rounds.",
            "", "## Main results", ""]

    rows = [[ATTACK_TITLES[r.attack], METHOD_TITLES[r.method], pct(r.accuracy), f"{r.macro_f1:.3f}",
             pct(r.missed), pct(r.false_alarms), pct(r.missed_at_5pct_fa), pct(r.attackers_excluded)]
            for r in table.itertuples()]
    text += [markdown_table(["Attack", "Method", "Accuracy", "Macro-F1", "Missed attacks",
                             "False alarms", "Missed at 5% false alarms", "Attackers excluded"], rows),
             "", "![Comparison](figures/comparison.png)", "",
             "## After the threshold fix", ""]

    rows = [[ATTACK_TITLES[r.attack], METHOD_TITLES[r.method], f"{r.fixed_macro_f1:.3f}",
             pct(r.fixed_missed), pct(r.fixed_false_alarms)] for r in table.itertuples()]
    text += [markdown_table(["Attack", "Method", "Macro-F1", "Missed attacks", "False alarms"], rows),
             "", "![Threshold fix](figures/threshold_fix.png)", "",
             "## F1 for each class", ""]

    rows = []
    for attack in ATTACKS:
        for method in METHODS:
            part = classes[(classes["attack"] == attack) & (classes["method"] == method)]
            rows.append([ATTACK_TITLES[attack], METHOD_TITLES[method]] + [f"{v:.3f}" for v in part["f1"]])
    text += [markdown_table(["Attack", "Method"] + CLASS_NAMES, rows),
             "", "![Confusion matrices](figures/confusion_matrices.png)", "",
             "## Training curves", "", "![Training curves](figures/training_curves.png)", "",
             "## Notes", "",
             "- This is one seed with one fixed client split, so small differences may be chance.",
             "- Missed attacks means attack records predicted as benign.",
             "- Missed at 5% false alarms sets the cutoff on this test set, like reading one point off an ROC curve.",
             "- Attackers excluded is the average share of attackers the server dropped per round.",
             "- `results.csv` also has `weighted_missed`, which uses the dataset's sampling weights. "
             "Those weights are dominated by DDoS and DoS traffic.", ""]

    with open(os.path.join(folder, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description="Make tables and charts from saved runs")
    parser.add_argument("--test_set", default="test1", choices=["test1", "test2", "test3"])
    args = parser.parse_args()

    folder = os.path.join("results", args.test_set)
    os.makedirs(os.path.join(folder, "figures"), exist_ok=True)

    saved = np.load(os.path.join(DATA_FOLDER, "clean", "data.npz"))
    y = saved["y_" + args.test_set]
    weights = saved["w_" + args.test_set]

    table, classes, runs = load_runs(folder, y, weights)
    table.round(6).to_csv(os.path.join(folder, "results.csv"), index=False)
    classes.round(4).to_csv(os.path.join(folder, "per_class.csv"), index=False)

    plot_comparison(table, folder)
    plot_curves(runs, folder)
    plot_confusion(runs, folder)
    plot_threshold(table, folder)
    write_report(table, classes, runs, folder, args.test_set, len(y))
    print("Report saved in", folder)


if __name__ == "__main__":
    main()
