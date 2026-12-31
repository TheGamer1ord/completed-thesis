# Loading the data and sharing it between the clients.
# Every dataset is a dictionary: data["train"] = (X, y)
# Class 0 must be benign traffic.

import numpy as np
import torch

PARTS = ["train", "probe", "val", "test", "test1", "test2", "test3"]


def load_data(path):
    # The .npz file needs X_train, y_train, X_probe, y_probe, X_val, y_val
    # and either X_test/y_test or X_test1..3/y_test1..3.
    # X should already be scaled.
    file = np.load(path)
    data = {}
    for part in PARTS:
        if "X_" + part not in file:
            continue
        X = torch.tensor(file["X_" + part], dtype=torch.float32)
        y = torch.tensor(file["y_" + part], dtype=torch.long)
        data[part] = (X, y)

    # Files from preprocess.py also store the clients and the attack.
    if "attack" in file:
        data["saved"] = {
            "client_id": file["client_id"],
            "attackers": file["attackers"].tolist(),
            "attack": str(file["attack"]),
        }
        if "target_class" in file:
            data["saved"]["target_class"] = int(file["target_class"])
        if "trigger_columns" in file:
            data["saved"]["trigger_columns"] = file["trigger_columns"]
            data["saved"]["trigger_value"] = float(file["trigger_value"])
    return data


def get_saved_setup(data, config):
    # Use the clients, attackers and attack stored in the file.
    saved = data["saved"]
    if config.attack not in ("none", saved["attack"]):
        raise ValueError("This file is prepared for attack '" + saved["attack"] + "'")

    client_id = saved["client_id"]
    config.attack = saved["attack"]
    config.clients = int(client_id.max()) + 1
    client_rows = [np.where(client_id == k)[0] for k in range(config.clients)]

    attackers = [] if config.attack == "none" else saved["attackers"]
    config.attackers = len(attackers)
    return client_rows, attackers


def get_eval_parts(data, config):
    # Without --final only the validation set is scored.
    if not config.final:
        return ["val"]
    if "test" in data:
        return ["test"]
    if config.test_set == "all":
        return [part for part in ["test1", "test2", "test3"] if part in data]
    return [config.test_set]


def make_fake_part(rng, centres, size, noise):
    num_classes = centres.shape[0]
    num_features = centres.shape[2]

    y = rng.permutation(np.arange(size) % num_classes)
    group = rng.integers(0, 2, size)
    X = centres[y, group] + rng.normal(0, noise, (size, num_features))

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    return X, y


def make_fake_data(seed, num_features=40, num_classes=7, noise=2.0):
    # Fake data, only for checking that the code runs.
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 1, (num_classes, 2, num_features))

    data = {}
    data["train"] = make_fake_part(rng, centres, 14000, noise)
    data["probe"] = make_fake_part(rng, centres, 73 * num_classes, noise)
    data["val"] = make_fake_part(rng, centres, 3500, noise)
    data["test"] = make_fake_part(rng, centres, 7000, noise)
    return data


def count_classes(data):
    biggest = 0
    for part in PARTS:
        if part in data:
            y = data[part][1]
            biggest = max(biggest, int(y.max()))
    return biggest + 1


def split_clients(y, num_clients, skew, rng, minimum=50):
    # Dirichlet split, so each client gets a different mix of classes.
    # Returns one array of row numbers for each client.
    y = y.numpy()

    while True:
        client_rows = [[] for _ in range(num_clients)]

        for c in np.unique(y):
            rows = rng.permutation(np.where(y == c)[0])
            shares = rng.dirichlet([skew] * num_clients)
            cuts = (np.cumsum(shares)[:-1] * len(rows)).astype(int)
            pieces = np.split(rows, cuts)
            for k in range(num_clients):
                client_rows[k].append(pieces[k])

        client_rows = [np.concatenate(rows) for rows in client_rows]

        # Try again if one client got too few rows.
        smallest = min(len(rows) for rows in client_rows)
        if smallest >= minimum:
            return client_rows
