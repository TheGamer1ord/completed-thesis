# Collecting a sample of rows while big files are read piece by piece.
# Rows with exactly the same features are kept only once, so the same
# record can never end up in both training and testing.

import numpy as np
import pandas as pd

# Most rows kept for one group (for example one attack type in one file).
GROUP_LIMIT = 50000


def row_hashes(table):
    # One number that stands for all the feature values of a row.
    return pd.util.hash_pandas_object(table, index=False).to_numpy()


def take(rows, where):
    return {key: (value.iloc[where].reset_index(drop=True) if key == "X" else value[where])
            for key, value in rows.items()}


def join(a, b):
    return {key: (pd.concat([a[key], b[key]], ignore_index=True) if key == "X"
                  else np.concatenate([a[key], b[key]])) for key in a}


def first_copies(hashes):
    # True for the first time each hash appears.
    return ~pd.Series(hashes).duplicated().to_numpy()


class Collector:
    def __init__(self, seed=0, limit=GROUP_LIMIT):
        self.rng = np.random.default_rng(seed)
        self.limit = limit
        self.groups = {}
        self.rows_read = 0
        self.limits = {}    # optional different limit for some groups

    def add(self, features, labels, groups, order):
        # features: table of inputs. labels: class name of each row.
        # Rows in the same group are later split together, sorted by `order`.
        if len(features) == 0:
            return
        features = features.reset_index(drop=True)
        self.rows_read += len(features)
        rows = {"X": features, "label": np.asarray(labels, dtype=object),
                "order": np.asarray(order, dtype=np.float64),
                "hash": row_hashes(features),
                # Every row gets a random ticket. The lowest tickets are kept.
                "ticket": self.rng.random(len(features))}
        groups = np.asarray(groups, dtype=object)

        for group, where in pd.Series(groups).groupby(groups, sort=False).indices.items():
            new = take(rows, where)
            limit = self.limits.get(group, self.limit)
            if group in self.groups:
                old = self.groups[group]
                if len(old["label"]) >= limit:
                    new = take(new, np.where(new["ticket"] < old["ticket"].max())[0])
                    if len(new["label"]) == 0:
                        continue
                new = join(old, new)
            new = take(new, np.where(first_copies(new["hash"]))[0])
            if len(new["label"]) > limit:
                new = take(new, np.argsort(new["ticket"])[:limit])
            self.groups[group] = new

    def result(self):
        names = list(self.groups)
        X = pd.concat([self.groups[g]["X"] for g in names], ignore_index=True)
        label = np.concatenate([self.groups[g]["label"] for g in names])
        order = np.concatenate([self.groups[g]["order"] for g in names])
        group = np.concatenate([np.full(len(self.groups[g]["label"]), g, dtype=object) for g in names])
        hashes = np.concatenate([self.groups[g]["hash"] for g in names])

        # Remove copies that sit in different groups. The earliest copy stays.
        by_time = np.argsort(order, kind="stable")
        keep = np.sort(by_time[first_copies(hashes[by_time])])
        return {"X": X.iloc[keep].reset_index(drop=True), "label": label[keep],
                "order": order[keep], "group": group[keep],
                "rows_read": self.rows_read, "cross_repeats": int(len(X) - len(keep))}
