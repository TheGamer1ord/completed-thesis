# Checks that the parts of the split do not overlap.

import hashlib

import numpy as np

from columns import CHAIN_DRIFT, IDENTIFIERS, LABEL_COLUMNS, SAMPLING_COLUMNS, is_analysis_column
from split_data import GAP_SECONDS, PART_NAMES


def row_keys(X):
    # One fingerprint for each row of feature values.
    X = np.ascontiguousarray(X, dtype=np.float32)
    X[np.isnan(X)] = np.nan
    X[X == 0] = 0.0
    return [hashlib.md5(row.tobytes()).hexdigest() for row in X]


def find_repeats(keys, seen):
    # True for rows whose features already appeared in an earlier part.
    return np.array([key in seen for key in keys], dtype=bool)


def check_features(features):
    banned = set(IDENTIFIERS + LABEL_COLUMNS + SAMPLING_COLUMNS + CHAIN_DRIFT)
    bad = [f for f in features if f in banned or is_analysis_column(f)]
    if bad:
        raise ValueError("These columns must not be inputs: " + ", ".join(bad))


def check_time_gaps(capture, part, timeline):
    # Inside every capture, parts must follow each other in time
    # with at least GAP_SECONDS between them.
    smallest = np.inf
    for c in np.unique(capture):
        inside = capture == c
        previous_end = None
        for p in range(len(PART_NAMES)):
            times = timeline[inside & (part == p)]
            if len(times) == 0:
                continue
            if previous_end is not None:
                gap = times.min() - previous_end
                if gap < GAP_SECONDS - 1e-6:
                    raise ValueError("Parts are too close in capture " + str(c))
                smallest = min(smallest, gap)
            previous_end = times.max()
    return float(smallest)


def check_no_shared_rows(row_lists):
    everything = np.concatenate(row_lists)
    if len(np.unique(everything)) != len(everything):
        raise ValueError("The same record is in more than one part")
