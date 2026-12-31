# Filling missing values and scaling the features.
# Everything here is learned from one part on the training side only.

import warnings

import numpy as np

CLIP = 10.0


def squash(X):
    # Traffic counts can be huge. A log makes them easier for the network.
    X = np.where(np.isfinite(X), X, np.nan)
    return np.sign(X) * np.log1p(np.abs(X))


def fill_missing(X, medians):
    return np.where(np.isnan(X), medians, X)


def fit_scaler(X):
    X = squash(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        medians = np.nanmedian(X, axis=0)
    medians = np.nan_to_num(medians, nan=0.0)

    X = fill_missing(X, medians)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    return {"medians": medians, "mean": mean, "std": std}


def apply_scaler(X, scaler):
    X = fill_missing(squash(X), scaler["medians"])
    X = (X - scaler["mean"]) / scaler["std"]
    return np.clip(X, -CLIP, CLIP).astype(np.float32)
