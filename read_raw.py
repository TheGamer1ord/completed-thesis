# Reading the raw flow files straight from the zip.
# Step 1 reads only the time and label columns, so we can plan the split.
# Step 2 reads the 202 features, but only for the rows we picked.

import gzip
import io
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

from columns import class_id, get_feature_names

INFO_COLUMNS = ["label", "split", "chain_id", "chain_age_s", "minute",
                "history_incomplete", "attacker_background", "sample_weight"]
WORKERS = 8


def list_flow_files(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if "/parts/" in n and ".flows" in n]
    return sorted(names)


def capture_of(name):
    # "ciciot2023/parts/XSS__XSS.pcap.flows.csv.gz" -> "XSS"
    return name.split("/")[-1].split("__")[0]


def open_file(zip_path, name):
    with zipfile.ZipFile(zip_path) as archive:
        return io.BytesIO(gzip.decompress(archive.read(name)))


def read_header(zip_path, name):
    with zipfile.ZipFile(zip_path) as archive:
        with gzip.open(archive.open(name), "rt") as text:
            return text.readline().strip().split(",")


def read_info_file(job):
    zip_path, name = job
    table = pd.read_csv(open_file(zip_path, name), usecols=INFO_COLUMNS)

    keep = (table["split"].isin(["train", "test"])
            & (table["history_incomplete"] == 0)
            & (table["attacker_background"] == 0))
    rows = np.where(keep)[0]
    table = table.iloc[rows]

    mapping = {label: class_id(label) for label in table["label"].unique()}
    return {
        "row": rows.astype(np.int32),
        "y": table["label"].map(mapping).to_numpy(dtype=np.int8),
        "chain": table["chain_id"].to_numpy(dtype=np.int16),
        "age": table["chain_age_s"].to_numpy(dtype=np.float64),
        "minute": table["minute"].to_numpy(dtype=np.int32),
        "weight": table["sample_weight"].to_numpy(dtype=np.float64),
    }


def read_info(zip_path, files):
    # Returns one long array per column, covering every kept row.
    jobs = [(zip_path, name) for name in files]
    results = []
    with Pool(WORKERS) as pool:
        for i, result in enumerate(pool.imap(read_info_file, jobs)):
            result["file_id"] = np.full(len(result["y"]), i, dtype=np.int16)
            results.append(result)
            if (i + 1) % 50 == 0:
                print("Scanned", i + 1, "/", len(files), "files", flush=True)

    info = {}
    for key in results[0]:
        info[key] = np.concatenate([r[key] for r in results])
    return info


def read_feature_file(job):
    zip_path, name, rows, features = job
    table = pd.read_csv(open_file(zip_path, name), usecols=features)
    return table[features].to_numpy(dtype=np.float64)[rows]


def read_features(zip_path, files, file_ids, rows, features):
    # Returns the features in the same order as file_ids and rows.
    X = np.zeros((len(rows), len(features)), dtype=np.float64)
    jobs = []
    places = []
    for f in np.unique(file_ids):
        where = np.where(file_ids == f)[0]
        jobs.append((zip_path, files[f], rows[where], features))
        places.append(where)

    with Pool(WORKERS) as pool:
        for i, values in enumerate(pool.imap(read_feature_file, jobs)):
            X[places[i]] = values
            if (i + 1) % 50 == 0:
                print("Loaded", i + 1, "/", len(jobs), "files", flush=True)
    return X


def get_features(zip_path, files):
    return get_feature_names(read_header(zip_path, files[0]))
