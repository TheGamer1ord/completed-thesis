# Score the saved CICIoT2023 models on clean test2 and poisoned test2.
# Example:
#   python score_test2.py

import json
import os

import numpy as np
import torch

from evaluate import evaluate
from model import QNet
from rewards import make_reward_table

MODEL_FOLDER = os.path.join("results", "test1", "models")
POISON_FILE = os.path.join("data", "split_70_10_10_10", "test2_poison", "data.npz")
OUT_FOLDER = os.path.join("results", "test2_poison")
ATTACKS = ["clean", "label_flip", "reward_poison", "sign_flip"]
METHODS = ["fedavg", "misscheck", "fedqcheck", "fedqcheck_a"]


def load_model(path, num_features, num_classes):
    model = QNet(num_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def accuracy(model, X, y):
    with torch.no_grad():
        predictions = model(X).argmax(dim=1)
    return float((predictions == y).float().mean())


def main():
    os.makedirs(OUT_FOLDER, exist_ok=True)
    poison = np.load(POISON_FILE)
    probe = (torch.tensor(poison["X_probe"]), torch.tensor(poison["y_probe"]))
    clean = (torch.tensor(poison["X_test2"]), torch.tensor(poison["y_test2"]))
    poisoned = (torch.tensor(poison["X_test2_poisoned"]), torch.tensor(poison["y_test2_poisoned"]))
    reward_table = make_reward_table(int(clean[1].max()) + 1)

    rows = []
    for attack in ATTACKS:
        for method in METHODS:
            path = os.path.join(MODEL_FOLDER, attack + "__" + method + ".pt")
            model = load_model(path, clean[0].shape[1], reward_table.shape[0])
            clean_scores = evaluate(model, clean, probe, reward_table)
            poison_scores = evaluate(model, poisoned, probe, reward_table)
            row = {
                "attack_during_training": attack,
                "method": method,
                "clean_accuracy": round(accuracy(model, clean[0], clean[1]), 4),
                "clean_macro_f1": round(clean_scores["macro_f1"], 4),
                "clean_missed": round(clean_scores["missed"], 4),
                "clean_false_alarms": round(clean_scores["false_alarms"], 4),
                "poison_accuracy": round(accuracy(model, poisoned[0], poisoned[1]), 4),
                "poison_macro_f1": round(poison_scores["macro_f1"], 4),
                "poison_missed": round(poison_scores["missed"], 4),
                "poison_false_alarms": round(poison_scores["false_alarms"], 4),
                "poison_fixed_macro_f1": round(poison_scores["fixed_macro_f1"], 4),
            }
            rows.append(row)
            print(attack, method, "clean f1", row["clean_macro_f1"], "poison f1", row["poison_macro_f1"], flush=True)

    with open(os.path.join(OUT_FOLDER, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("Saved", OUT_FOLDER)


if __name__ == "__main__":
    main()
