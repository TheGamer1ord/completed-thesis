# Add a synthetic backdoor poison to test2.
# The trigger is written into the attack records. The true labels stay the same.
# This script does not train a model.
#
# Example:
#   python poison_test.py

import json
import os

import numpy as np

from poison_attacks import TRIGGER_SIZE, TRIGGER_VALUE

DATA_FILE = os.path.join("data", "split_70_10_10_10", "clean", "data.npz")
OUT_FOLDER = os.path.join("data", "split_70_10_10_10", "test2_poison")
SEED = 0


def main():
    os.makedirs(OUT_FOLDER, exist_ok=True)
    clean = np.load(DATA_FILE)
    X = clean["X_test2"]
    y = clean["y_test2"]

    rng = np.random.default_rng(SEED)
    columns = np.sort(rng.choice(X.shape[1], TRIGGER_SIZE, replace=False))
    attack_rows = np.where(y != 0)[0]

    poisoned = X.copy()
    poisoned[np.ix_(attack_rows, columns)] = TRIGGER_VALUE

    np.savez_compressed(
        os.path.join(OUT_FOLDER, "data.npz"),
        X_test2=X,
        y_test2=y,
        X_test2_poisoned=poisoned,
        y_test2_poisoned=y,
        poisoned_rows=attack_rows,
        trigger_columns=columns,
        trigger_value=np.array(TRIGGER_VALUE),
        X_probe=clean["X_probe"],
        y_probe=clean["y_probe"],
    )

    summary = {
        "source": DATA_FILE,
        "test_set": "test2",
        "records": int(len(y)),
        "attack_records_poisoned": int(len(attack_rows)),
        "trigger_columns": columns.tolist(),
        "trigger_value": TRIGGER_VALUE,
        "labels_changed": 0,
        "note": "Only attack features change. True labels are kept for scoring.",
    }
    with open(os.path.join(OUT_FOLDER, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved", OUT_FOLDER)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
