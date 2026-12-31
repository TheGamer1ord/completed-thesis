# Prepare the downloaded datasets and save a poisoned copy for each attack.
# This script does not train a model.
#
# 80% training side: 70% train, 5% validation, 5% server
# 20% testing side:  test1 and test2, 10% each
#
# Examples:
#   python prepare_datasets.py
#   python prepare_datasets.py --only TON_IoT

import argparse
import json
import os
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

from dataset_readers import READERS
from leakage_check import find_repeats, row_keys
from poison_attacks import ATTACK_FOLDERS, make_poisoned
from sampling import pick_attackers, share_out, split_clients
from scaling import apply_scaler, fit_scaler
# These shares are only for the new datasets. CICIoT2023 keeps the split in split_data.py.
PART_NAMES = ["train", "val", "server", "test1", "test2"]
PART_SHARES = [0.70, 0.05, 0.05, 0.10, 0.10]

OUT_FOLDER = os.path.join("data", "poisoned")
SEED = 0
CLIENTS = 10
ATTACKERS = 3
SKEW = 0.3
BENIGN_TOTAL = 60000    # most benign records kept
ATTACK_TOTAL = 20000    # most records kept for each attack class
MIN_CLASS_ROWS = 300    # classes with fewer records are left out
MIN_PART_ROWS = 10      # and so are classes with fewer than this in any part
MAX_CATEGORIES = 15
GAP_SHARE = 0.01        # 1% of each group is skipped between two parts


def cut_in_order(rows, time, parts, gap):
    # Give consecutive blocks of `rows` to the listed parts.
    shares = np.array([PART_SHARES[p] for p in parts])
    shares = shares / shares.sum()
    gap_size = int(len(rows) * gap)
    usable = len(rows) - gap_size * (len(parts) - 1)
    sizes = share_out(np.maximum((shares * 1e6).astype(int), 1), usable)

    result = {}
    start = 0
    for p, size in zip(parts, sizes):
        end = start + size
        # Records with the same timestamp stay in the same part.
        if gap > 0 and start < end < len(rows):
            end = max(end, np.searchsorted(time, time[end - 1], side="right"))
        result[p] = rows[start:end]
        start = end + gap_size
    return result


def split_groups(group, order, how):
    part = np.full(len(group), -1)
    gap = 0.0 if how == "random" else GAP_SHARE
    for name, rows in pd.Series(group).groupby(group, sort=False).indices.items():
        rows = rows[np.argsort(order[rows], kind="stable")]
        parts = list(range(len(PART_NAMES)))
        if how == "official":
            parts = [3, 4] if name.startswith("test|") else [0, 1, 2]
        for p, chosen in cut_in_order(rows, order[rows], parts, gap).items():
            part[chosen] = p
    return part


def class_totals(y, part, num_classes, how):
    # How many records of each class to keep over all five parts.
    totals = [BENIGN_TOTAL] + [ATTACK_TOTAL] * (num_classes - 1)
    if how == "official":
        # The official train and test files have other proportions,
        # so cut each class down until it fits 80/10/10.
        for c in range(num_classes):
            for p in range(len(PART_NAMES)):
                available = np.sum((part == p) & (y == c))
                totals[c] = min(totals[c], available / PART_SHARES[p])
    return totals


def sample_rows(y, group, part, totals, rng):
    # Limit the size of each class in each part.
    group_id = pd.factorize(group)[0]
    keep = np.zeros(len(y), dtype=bool)
    for p in range(len(PART_NAMES)):
        for c in range(len(totals)):
            rows = np.where((part == p) & (y == c))[0]
            if len(rows) == 0:
                continue
            limit = int(round(totals[c] * PART_SHARES[p]))
            if len(rows) > limit:
                ids, counts = np.unique(group_id[rows], return_counts=True)
                chosen = [rng.choice(rows[group_id[rows] == g], n, replace=False)
                          for g, n in zip(ids, share_out(counts, limit))]
                rows = np.concatenate(chosen)
            keep[rows] = True
    return keep


def encode(table, is_train):
    # Turn text columns into 0/1 columns. The categories come from training rows only.
    columns, names = [], []
    for column in table.columns:
        values = table[column]
        if pd.api.types.is_numeric_dtype(values):
            columns.append(values.to_numpy(dtype=np.float64))
            names.append(column)
        else:
            values = values.astype(object).fillna("missing").astype(str)
            for category in values[is_train].value_counts().index[:MAX_CATEGORIES]:
                columns.append((values == category).to_numpy(dtype=np.float64))
                names.append(column + "=" + category)
    return np.column_stack(columns), np.array(names)


def changing_columns(X):
    # True for columns that have more than one value.
    high = np.where(np.isnan(X), -np.inf, X).max(axis=0)
    low = np.where(np.isnan(X), np.inf, X).min(axis=0)
    return high > low


def drop_repeats(parts):
    # After scaling a few more rows can become identical.
    seen = set()
    removed = 0
    for name in PART_NAMES:
        X, y = parts[name]
        keys = row_keys(X.copy())
        repeat = find_repeats(keys, seen)
        seen.update(keys)
        removed += int(repeat.sum())
        parts[name] = (X[~repeat], y[~repeat])
    return removed


def pick_probe(y, num_classes, rng):
    # About 500 records, shared equally between classes.
    per_class = round(511 / num_classes)
    chosen = []
    for c in range(num_classes):
        rows = np.where(y == c)[0]
        chosen.append(rng.choice(rows, min(per_class, len(rows)), replace=False))
    return np.concatenate(chosen)


def count(y, classes):
    return {name: int((y == c).sum()) for c, name in enumerate(classes)}


def percent(counts):
    total = sum(counts.values())
    return {name: round(100 * n / total, 1) for name, n in counts.items()}


def prepare(name):
    reader, how = READERS[name]
    rng = np.random.default_rng(SEED)
    print("Reading", name, flush=True)
    data = reader()

    # Split each group, then leave out classes that are too small.
    part = split_groups(data["group"], data["order"], how)
    label = data["label"].astype(str)
    totals = pd.Series(label).value_counts()
    classes, dropped = ["benign"], []
    for c in sorted(totals.index):
        if c == "benign":
            continue
        smallest = min(np.sum((label == c) & (part == p)) for p in range(len(PART_NAMES)))
        if totals[c] < MIN_CLASS_ROWS or smallest < MIN_PART_ROWS:
            dropped.append(c)
        else:
            classes.append(c)

    use = np.isin(label, classes)
    table = data["X"][use].reset_index(drop=True)
    y = pd.Series(label[use]).map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=np.int64)
    group, part = data["group"][use], part[use]

    in_gaps = int((part < 0).sum())
    before = {p_name: int((part == p).sum()) for p, p_name in enumerate(PART_NAMES)}
    keep = sample_rows(y, group, part, class_totals(y, part, len(classes), how), rng)
    table, y, part = table[keep].reset_index(drop=True), y[keep], part[keep]

    X, features = encode(table, part == 0)
    varies = changing_columns(X[part == 0])
    X, features = X[:, varies], features[varies]

    scaler = fit_scaler(X[part == 2])
    X = apply_scaler(X, scaler)
    parts = {p_name: (X[part == p], y[part == p]) for p, p_name in enumerate(PART_NAMES)}
    removed = drop_repeats(parts)

    y_train = parts["train"][1]
    client_id = split_clients(y_train, CLIENTS, SKEW, rng)
    attackers = pick_attackers(y_train, client_id, CLIENTS, ATTACKERS, rng)
    probe = pick_probe(parts["server"][1], len(classes), rng)

    clean = {"client_id": client_id, "attackers": attackers, "class_names": np.array(classes),
             "X_probe": parts["server"][0][probe], "y_probe": parts["server"][1][probe]}
    for p_name in PART_NAMES:
        clean["X_" + p_name], clean["y_" + p_name] = parts[p_name]

    out = os.path.join(OUT_FOLDER, name)
    attacks = {}
    for folder, (attack, text) in ATTACK_FOLDERS.items():
        poisoned = make_poisoned(folder, clean, len(classes), rng)
        os.makedirs(os.path.join(out, folder), exist_ok=True)
        np.savez_compressed(os.path.join(out, folder, "data.npz"), **poisoned)
        info = {"description": text}
        if "y_train_true" in poisoned:
            info["labels_changed"] = int((poisoned["y_train"] != y_train).sum())
        if "target_class" in poisoned:
            info["target_class"] = classes[int(poisoned["target_class"])]
        if "trigger_columns" in poisoned:
            info["trigger_features"] = features[poisoned["trigger_columns"]].tolist()
        attacks[folder] = info

    np.savez(os.path.join(out, "scaler.npz"), features=features, **scaler)
    is_attacker = np.isin(client_id, attackers)
    saved = {p: len(parts[p][1]) for p in PART_NAMES}
    summary = {
        "dataset": name,
        "split_by": how,
        "rows_read": data["rows_read"],
        "features": len(features),
        "classes": classes,
        "classes_dropped_too_small": dropped,
        "records_before_sampling": before,
        "percent_before_sampling": percent(before),
        "records_saved": saved,
        "percent_saved": percent(saved),
        "classes_saved": {p: count(parts[p][1], classes) for p in PART_NAMES},
        "probe": count(clean["y_probe"], classes),
        "clients": CLIENTS,
        "attackers": attackers.tolist(),
        "attacker_share_of_attack_records": round(float(is_attacker[y_train != 0].mean()), 3),
        "records_dropped_in_gaps": in_gaps,
        "repeats_removed_between_groups": data["cross_repeats"],
        "repeats_removed_after_scaling": removed,
        "scaler_fitted_on": "server",
        "attacks": attacks,
    }
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Finished", name, saved, flush=True)
    return summary


def safe_prepare(name):
    try:
        prepare(name)
        return None
    except Exception:
        print("FAILED", name, traceback.format_exc(), flush=True)
        return name


def write_overview():
    rows = []
    for name in READERS:
        path = os.path.join(OUT_FOLDER, name, "summary.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                s = json.load(f)
            row = {"dataset": name, "split_by": s["split_by"], "features": s["features"],
                   "classes": len(s["classes"])}
            row.update(s["records_saved"])
            row["attackers"] = " ".join(map(str, s["attackers"]))
            row["class_names"] = " ".join(s["classes"])
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_FOLDER, "overview.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description="Prepare poisoned copies of the downloaded datasets")
    parser.add_argument("--only", nargs="+", choices=list(READERS), default=list(READERS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.makedirs(OUT_FOLDER, exist_ok=True)

    with Pool(min(args.workers, len(args.only))) as pool:
        failed = [name for name in pool.imap_unordered(safe_prepare, args.only) if name]
    write_overview()
    print("Saved in", OUT_FOLDER)
    if failed:
        print("These datasets failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
