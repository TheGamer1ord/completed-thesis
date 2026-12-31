# Picking a smaller sample from each part and sharing it between clients.

import numpy as np

from columns import CLASS_NAMES
from split_data import PART_SHARES

# Records per class for the whole dataset. Each part gets its share of this,
# so a 10% test set gets 3,000 records of each attack class.
ATTACK_TOTAL = 30000
BENIGN_TOTAL = 90000


def part_limit(part, c):
    total = BENIGN_TOTAL if c == 0 else ATTACK_TOTAL
    return int(round(total * PART_SHARES[part]))


def share_out(counts, limit):
    # Split `limit` between captures in proportion to their size.
    if counts.sum() <= limit:
        return counts.copy()
    exact = counts * limit / counts.sum()
    taken = np.floor(exact).astype(int)
    left = limit - taken.sum()
    order = np.argsort(-(exact - taken), kind="stable")
    taken[order[:left]] += 1
    return taken


def sample_part(part_number, part, y, capture, rng, extra=0.0):
    # Returns the chosen rows and a weight correction for each row.
    chosen = []
    correction = []
    rows = np.where(part == part_number)[0]

    for c in range(len(CLASS_NAMES)):
        class_rows = rows[y[rows] == c]
        if len(class_rows) == 0:
            continue
        limit = int(part_limit(part_number, c) * (1 + extra))
        captures, counts = np.unique(capture[class_rows], return_counts=True)
        taken = share_out(counts, limit)

        for cap, count, take in zip(captures, counts, taken):
            if take == 0:
                continue
            pool = class_rows[capture[class_rows] == cap]
            picked = rng.choice(pool, size=take, replace=False)
            chosen.append(picked)
            correction.append(np.full(take, count / take))

    return np.concatenate(chosen), np.concatenate(correction)


def split_clients(y, num_clients, skew, rng, minimum=50):
    # Dirichlet split: each client gets a different mix of classes.
    while True:
        client_rows = [[] for _ in range(num_clients)]
        for c in np.unique(y):
            rows = rng.permutation(np.where(y == c)[0])
            shares = rng.dirichlet([skew] * num_clients)
            cuts = (np.cumsum(shares)[:-1] * len(rows)).astype(int)
            for k, piece in enumerate(np.split(rows, cuts)):
                client_rows[k].append(piece)
        client_rows = [np.concatenate(r) for r in client_rows]
        if min(len(r) for r in client_rows) >= minimum:
            client_id = np.zeros(len(y), dtype=np.int64)
            for k, r in enumerate(client_rows):
                client_id[r] = k
            return client_id


def pick_attackers(y, client_id, num_clients, num_attackers, rng):
    # Pick attackers at random, but skip draws where they hold far more
    # or far less of the attack records than their share of clients.
    wanted = num_attackers / num_clients
    is_attack = y != 0
    while True:
        attackers = np.sort(rng.permutation(num_clients)[:num_attackers])
        share = np.isin(client_id[is_attack], attackers).mean()
        if abs(share - wanted) <= 0.1:
            return attackers
