# Prepare the CICIoT2023 data. This script does not train a model.
#
# 70% training side: 60% train, 5% validation, 5% server
# 30% testing side:  test1, test2 and test3, 10% each
#
# Example:
#   python preprocess.py

import argparse
import json
import os

import numpy as np

from attacks import POISONED_REWARD, SIGN_FLIP_SCALE
from columns import CLASS_NAMES
from leakage_check import (check_features, check_no_shared_rows, check_time_gaps,
                           find_repeats, row_keys)
from read_raw import capture_of, get_features, list_flow_files, read_features, read_info
from rewards import BENIGN
from sampling import part_limit, pick_attackers, sample_part, split_clients
from scaling import apply_scaler, fit_scaler
from split_data import GAP_SECONDS, PART_NAMES, split_all

SEED = 0
CLIENTS = 10
ATTACKERS = 3
SKEW = 0.3
PROBE_PER_CLASS = 73


def get_args():
    parser = argparse.ArgumentParser(description="Prepare CICIoT2023 data, no training")
    parser.add_argument("--zip", default=r"C:\Users\Abrars_Laptop\Downloads\ciciot2023_v13.zip")
    parser.add_argument("--out", default=os.path.join("data", "split_70_10_10_10"))
    return parser.parse_args()


def count_classes(y):
    return {name: int((y == c).sum()) for c, name in enumerate(CLASS_NAMES)}


def shares_of(counts):
    total = sum(counts.values())
    result = {name: round(100 * n / total, 1) for name, n in counts.items()}
    result["training_side_total"] = round(100 * (counts["train"] + counts["val"] + counts["server"]) / total, 1)
    return result


def trim_to_limit(y, part_number, rng):
    # Cut each class back to its limit after repeats were removed.
    keep = np.zeros(len(y), dtype=bool)
    for c in range(len(CLASS_NAMES)):
        rows = np.where(y == c)[0]
        limit = part_limit(part_number, c)
        if len(rows) > limit:
            rows = rng.choice(rows, size=limit, replace=False)
        keep[rows] = True
    return keep


def build_parts(zip_path, files, features, info, capture, part, rng):
    # Sample every part, load its features and drop repeated rows.
    samples = []
    for p in range(len(PART_NAMES)):
        extra = 0.0 if p == 0 else 0.25
        samples.append(sample_part(p, part, info["y"], capture, rng, extra))

    all_rows = np.concatenate([rows for rows, _ in samples])
    X_all = read_features(zip_path, files, info["file_id"][all_rows], info["row"][all_rows], features)

    parts = {}
    removed = {}
    seen = set()
    start = 0
    for p, (rows, correction) in enumerate(samples):
        X = X_all[start:start + len(rows)]
        start += len(rows)
        y = info["y"][rows].astype(np.int64)
        weight = info["weight"][rows] * correction

        keys = row_keys(X)
        repeat = find_repeats(keys, seen)
        removed[PART_NAMES[p]] = count_classes(y[repeat])
        X, y, weight, rows = X[~repeat], y[~repeat], weight[~repeat], rows[~repeat]
        keys = [k for k, r in zip(keys, repeat) if not r]

        keep = trim_to_limit(y, p, rng)
        for c in range(len(CLASS_NAMES)):
            before = np.sum(y == c)
            after = np.sum(y[keep] == c)
            if after > 0:
                weight[y == c] *= before / after

        seen.update(k for k, kept in zip(keys, keep) if kept)
        parts[PART_NAMES[p]] = {"X": X[keep], "y": y[keep], "w": weight[keep],
                                "rows": rows[keep], "capture": capture[rows[keep]]}

    check_no_shared_rows([parts[name]["rows"] for name in PART_NAMES])
    return parts, removed


def remove_repeats(parts):
    # Clipping can make a few more rows identical, so check once more.
    seen = set()
    removed = 0
    for name in PART_NAMES:
        keys = row_keys(parts[name]["X"])
        repeat = find_repeats(keys, seen)
        removed += int(repeat.sum())
        parts[name] = {k: v[~repeat] for k, v in parts[name].items()}
        seen.update(keys)
    return removed


def pick_probe(y, rng):
    chosen = []
    for c, name in enumerate(CLASS_NAMES):
        rows = np.where(y == c)[0]
        if len(rows) < PROBE_PER_CLASS:
            print("Warning:", name, "has only", len(rows), "server records")
        chosen.append(rng.choice(rows, size=min(PROBE_PER_CLASS, len(rows)), replace=False))
    return np.concatenate(chosen)


def save_npz(path, arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)
    print("Saved", path)


def save_json(path, content):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2)
    print("Saved", path)


def save_attack_folders(out, clean, attackers):
    save_npz(os.path.join(out, "clean", "data.npz"), clean)

    # Label flipping: the attackers' attack records are labelled benign.
    flipped = dict(clean)
    y = clean["y_train"].copy()
    is_attacker = np.isin(clean["client_id"], attackers)
    y[is_attacker] = BENIGN
    flipped["y_train"] = y
    flipped["y_train_true"] = clean["y_train"]
    flipped["attack"] = np.array("label")
    save_npz(os.path.join(out, "label_flip", "data.npz"), flipped)

    # Reward poisoning and sign flipping keep the records unchanged.
    # The attack happens during training.
    reward = dict(clean)
    reward["attack"] = np.array("reward")
    reward["poisoned_reward"] = np.array(POISONED_REWARD)
    save_npz(os.path.join(out, "reward_poison", "data.npz"), reward)

    sign = dict(clean)
    sign["attack"] = np.array("sign")
    sign["sign_flip_scale"] = np.array(SIGN_FLIP_SCALE)
    save_npz(os.path.join(out, "sign_flip", "data.npz"), sign)
    return y


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(SEED)

    files = list_flow_files(args.zip)
    features = get_features(args.zip, files)
    check_features(features)

    print("Step 1: reading times and labels")
    info = read_info(args.zip, files)
    capture_names = sorted(set(capture_of(f) for f in files))
    file_capture = np.array([capture_names.index(capture_of(f)) for f in files])
    capture = file_capture[info["file_id"]]

    print("Step 2: splitting by time")
    part, timeline = split_all(capture, info["chain"], info["age"], info["y"], len(capture_names))
    smallest_gap = check_time_gaps(capture, part, timeline)

    print("Step 3: sampling and loading features")
    parts, removed = build_parts(args.zip, files, features, info, capture, part, rng)

    print("Step 4: scaling with the server part only")
    scaler = fit_scaler(parts["server"]["X"])
    for name in PART_NAMES:
        parts[name]["X"] = apply_scaler(parts[name]["X"], scaler)
    removed_after_scaling = remove_repeats(parts)

    print("Step 5: saving")
    y_train = parts["train"]["y"]
    client_id = split_clients(y_train, CLIENTS, SKEW, rng)
    attackers = pick_attackers(y_train, client_id, CLIENTS, ATTACKERS, rng)
    probe = pick_probe(parts["server"]["y"], rng)

    clean = {"client_id": client_id, "attackers": attackers, "attack": np.array("none"),
             "X_probe": parts["server"]["X"][probe], "y_probe": parts["server"]["y"][probe]}
    for name in PART_NAMES:
        clean["X_" + name] = parts[name]["X"]
        clean["y_" + name] = parts[name]["y"]
        clean["w_" + name] = parts[name]["w"]
        clean["capture_" + name] = parts[name]["capture"]
    clean["capture_names"] = np.array(capture_names)

    y_flipped = save_attack_folders(args.out, clean, attackers)
    np.savez(os.path.join(args.out, "scaler.npz"), features=np.array(features), **scaler)

    pool = {name: int(np.sum(part == p)) for p, name in enumerate(PART_NAMES)}
    pool_attacks = {name: int(np.sum((part == p) & (info["y"] != BENIGN)))
                    for p, name in enumerate(PART_NAMES)}
    saved = {name: len(parts[name]["y"]) for name in PART_NAMES}

    per_capture = {}
    for c, cap in enumerate(capture_names):
        inside = capture == c
        main_class = info["y"][inside].max()
        guide = inside & (info["y"] == main_class)
        per_capture[cap] = {name: int(np.sum(guide & (part == p))) for p, name in enumerate(PART_NAMES)}

    summary = {
        "source": args.zip,
        "features": len(features),
        "classes": CLASS_NAMES,
        "clients": CLIENTS,
        "attackers": attackers.tolist(),
        "records_before_sampling": pool,
        "percent_before_sampling": shares_of(pool),
        "attack_percent_before_sampling": shares_of(pool_attacks),
        "records_saved": saved,
        "percent_saved": shares_of(saved),
        "classes_saved": {name: count_classes(parts[name]["y"]) for name in PART_NAMES},
        "probe": count_classes(clean["y_probe"]),
        "label_flip_train": count_classes(y_flipped),
        "leakage_checks": {
            "label_or_id_columns_in_inputs": 0,
            "records_shared_between_parts": 0,
            "required_gap_seconds": GAP_SECONDS,
            "smallest_gap_seconds": round(smallest_gap, 1),
            "records_dropped_in_gaps": int(np.sum(part < 0)),
            "repeated_rows_removed": removed,
            "repeated_rows_removed_after_scaling": removed_after_scaling,
            "scaler_fitted_on": "server",
        },
        "records_per_capture": per_capture,
    }
    save_json(os.path.join(args.out, "summary.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "records_per_capture"}, indent=2))


if __name__ == "__main__":
    main()
