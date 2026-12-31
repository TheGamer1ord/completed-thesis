# Train every method under every attack and score them on one test set.
# Several runs happen at the same time to save time.
# Example:
#   python run_experiments.py --test_set test1

import argparse
import contextlib
import io
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from config import get_config
from data import load_data
from train import run_training

DATA_FOLDER = os.path.join("data", "split_70_10_10_10")
ATTACKS = ["clean", "label_flip", "reward_poison", "sign_flip"]
METHODS = ["fedavg", "misscheck", "fedqcheck", "fedqcheck_a"]


def get_args():
    parser = argparse.ArgumentParser(description="Run all experiments on one test set")
    parser.add_argument("--test_set", default="test1", choices=["test1", "test2", "test3"])
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def run_one(job):
    attack, method, test_set, rounds, seed, out = job
    name = attack + "__" + method
    result_path = os.path.join(out, "runs", name + ".json")

    # Skip runs that are already finished.
    if os.path.exists(result_path):
        return name

    torch.set_num_threads(1)
    path = os.path.join(DATA_FOLDER, attack, "data.npz")
    config = get_config(["--data", path, "--method", method, "--final",
                         "--test_set", test_set, "--rounds", str(rounds), "--seed", str(seed)])

    # Load only the test set we are using.
    full = load_data(path)
    data = {key: full[key] for key in ["train", "probe", "val", test_set, "saved"]}
    del full

    log = {}
    with contextlib.redirect_stdout(io.StringIO()):
        scores = run_training(config, data, log)

    torch.save(log["model"].state_dict(), os.path.join(out, "models", name + ".pt"))
    np.savez_compressed(os.path.join(out, "runs", name + ".npz"),
                        q_values=torch.stack(log["q_values"]).numpy(),
                        probe_q_values=torch.stack(log["probe_q_values"]).numpy())

    result = {"attack": attack, "method": method, "test_set": test_set,
              "seed": seed, "rounds": rounds, "scores": scores,
              "val_curve": log["val_curve"],
              "excluded_per_round": [float(e) for e in log["excluded"]]}
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    return name


def main():
    args = get_args()
    out = os.path.join("results", args.test_set)
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    os.makedirs(os.path.join(out, "models"), exist_ok=True)

    jobs = []
    for attack in ATTACKS:
        for method in METHODS:
            jobs.append((attack, method, args.test_set, args.rounds, args.seed, out))

    with Pool(args.workers) as pool:
        for i, name in enumerate(pool.imap_unordered(run_one, jobs)):
            print("Finished", i + 1, "/", len(jobs), name, flush=True)

    print("Results saved in", out)


if __name__ == "__main__":
    main()
