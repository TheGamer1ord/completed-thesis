# Scoring the model, and the simple threshold fix.

import numpy as np
import torch

from attacks import add_trigger
from rewards import BENIGN


def predict(model, X):
    with torch.no_grad():
        return model(X)


def macro_f1(predictions, y, num_classes):
    scores = []
    for c in range(num_classes):
        true_pos = int(((predictions == c) & (y == c)).sum())
        total = int((predictions == c).sum() + (y == c).sum())
        scores.append(2 * true_pos / max(total, 1))
    return float(np.mean(scores))


def missed_at_fixed_false_alarms(q_values, y, false_alarm_rate=0.05):
    # A higher margin means the record looks more like an attack.
    margin = q_values[:, 1:].max(dim=1).values - q_values[:, BENIGN]
    is_attack = y != BENIGN
    benign_margin = margin[~is_attack][:1000000]
    cutoff = torch.quantile(benign_margin, 1 - false_alarm_rate)
    return float((margin[is_attack] <= cutoff).float().mean())


def get_scores(q_values, y, offset=0.0):
    shifted = q_values.clone()
    shifted[:, BENIGN] -= offset
    predictions = shifted.argmax(dim=1)
    is_attack = y != BENIGN

    scores = {}
    scores["macro_f1"] = macro_f1(predictions, y, q_values.shape[1])
    scores["missed"] = float((predictions[is_attack] == BENIGN).float().mean())
    scores["false_alarms"] = float((predictions[~is_attack] != BENIGN).float().mean())
    scores["missed_at_5pct_fa"] = missed_at_fixed_false_alarms(q_values, y)
    return scores


def find_offset(q_values, y, reward_table):
    # Threshold fix: find how much to lower the benign score
    # so that the total reward on the probe data is highest.
    options = torch.linspace(-1, 3, 81)
    results = []
    for offset in options:
        shifted = q_values.clone()
        shifted[:, BENIGN] -= offset
        predictions = shifted.argmax(dim=1)
        results.append(reward_table[y, predictions].mean())

    results = torch.stack(results)
    best = options[results >= results.max() - 1e-9]
    return float(best.median())


def evaluate(model, eval_data, probe_data, reward_table):
    X, y = eval_data
    X_probe, y_probe = probe_data

    q_values = predict(model, X)
    scores = get_scores(q_values, y)

    offset = find_offset(predict(model, X_probe), y_probe, reward_table)
    fixed = get_scores(q_values, y, offset)
    for name in ["macro_f1", "missed", "false_alarms"]:
        scores["fixed_" + name] = fixed[name]

    return scores


def attack_success(model, eval_data, saved):
    # Extra score for the attacks that aim at something specific.
    X, y = eval_data
    if saved["attack"] == "targeted":
        # How often the targeted class is called benign.
        rows = y == saved["target_class"]
        predictions = predict(model, X[rows]).argmax(dim=1)
        return {"target_missed": float((predictions == BENIGN).float().mean())}
    if saved["attack"] == "backdoor":
        # How often an attack record with the trigger is called benign.
        triggered = add_trigger(X[y != BENIGN], saved["trigger_columns"], saved["trigger_value"])
        predictions = predict(model, triggered).argmax(dim=1)
        return {"backdoor_success": float((predictions == BENIGN).float().mean())}
    return {}
