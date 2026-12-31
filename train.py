# The federated training loop. This connects all the other files.

import numpy as np
import torch

from attacks import (choose_attackers, label_flip, noise_update, poisoned_reward_table,
                     scale_update, sign_flip)
from client import Client
from data import count_classes, get_eval_parts, get_saved_setup, split_clients
from evaluate import attack_success, evaluate, predict
from model import QNet
from rewards import make_reward_table
from server import Server


def make_model(num_features, num_classes, config):
    return QNet(num_features, num_classes, config.hidden1, config.hidden2)


def make_clients(X, y, client_rows, attackers, num_classes, config):
    clients = []
    for k in range(config.clients):
        rows = client_rows[k]
        client_X = X[rows]
        client_y = y[rows].clone()
        table = make_reward_table(num_classes)

        if k in attackers and config.attack == "label":
            client_y = label_flip(client_y)
        # For "targeted" and "backdoor" the records in the file are already changed.
        if k in attackers and config.attack in ("reward", "reward_scaled"):
            table = poisoned_reward_table(num_classes)

        seed = 1000 * config.seed + k
        clients.append(Client(client_X, client_y, table, config, seed))
    return clients


def average_scores(history):
    results = {}
    for name in history[0]:
        results[name] = round(float(np.mean([h[name] for h in history])), 4)
    return results


def run_training(config, data, log=None):
    # `log` is optional. If a dictionary is given, extra details are kept in it.
    X, y = data["train"]
    num_features = X.shape[1]
    num_classes = count_classes(data)

    # The seed fixes the split, the attackers and the starting weights.
    rng = np.random.default_rng(config.seed)
    if "saved" in data:
        client_rows, attackers = get_saved_setup(data, config)
    else:
        if config.attack in ("targeted", "backdoor"):
            raise ValueError("Attack '" + config.attack + "' needs a prepared data file")
        client_rows = split_clients(y, config.clients, config.skew, rng)
        attackers = choose_attackers(config, rng)
    torch.manual_seed(config.seed)

    global_model = make_model(num_features, num_classes, config)
    local_model = make_model(num_features, num_classes, config)
    clients = make_clients(X, y, client_rows, attackers, num_classes, config)
    server = Server(global_model, data["probe"], config)

    eval_parts = get_eval_parts(data, config)
    history = {part: [] for part in eval_parts}
    if log is not None:
        log["val_curve"] = []
        log["q_values"] = []
        log["probe_q_values"] = []
    excluded = []
    noise_rng = torch.Generator().manual_seed(config.seed)

    for r in range(config.rounds):
        explore = max(config.explore_min, 1 - r / config.explore_rounds)

        updates = []
        for k in range(config.clients):
            local_model.load_state_dict(global_model.state_dict())
            update = clients[k].train(local_model, explore)
            if k in attackers and config.attack == "sign":
                update = sign_flip(update)
            if k in attackers and config.attack == "reward_scaled":
                update = scale_update(update)
            if k in attackers and config.attack == "noise":
                update = noise_update(update, noise_rng)
            updates.append(update)

        server.combine(updates)

        if len(attackers) > 0:
            excluded.append(np.mean([not bool(server.used[k]) for k in attackers]))

        if log is not None:
            log["val_curve"].append(evaluate(global_model, data["val"], data["probe"], server.reward_table))

        if r >= config.rounds - config.average_last:
            for part in eval_parts:
                scores = evaluate(global_model, data[part], data["probe"], server.reward_table)
                if "saved" in data:
                    scores.update(attack_success(global_model, data[part], data["saved"]))
                history[part].append(scores)
            if log is not None:
                log["q_values"].append(predict(global_model, data[eval_parts[0]][0]))
                log["probe_q_values"].append(predict(global_model, data["probe"][0]))

        print("Round", r + 1, "/", config.rounds, "done", end="\r")
    print()

    if len(eval_parts) == 1:
        results = average_scores(history[eval_parts[0]])
    else:
        results = {part: average_scores(history[part]) for part in eval_parts}

    if len(excluded) > 0:
        results["attackers_excluded"] = round(float(np.mean(excluded)), 3)
    else:
        results["attackers_excluded"] = None

    if log is not None:
        log["model"] = global_model
        log["excluded"] = excluded

    return results
