# One reader for each downloaded dataset.
# Every reader drops ID columns (IP addresses, ports, timestamps),
# turns labels into class names and hands the rows to a Collector.

import glob
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
import pandas as pd

from collect_rows import Collector

FOLDER = "datasets"
CHUNK = 200000


# ---------- helpers ----------

def find_zip(name):
    return zipfile.ZipFile(glob.glob(os.path.join(FOLDER, name, "*.zip"))[0])


def open_member(archive, ending):
    for member in archive.namelist():
        if member.endswith(ending):
            return archive.open(member)
    raise FileNotFoundError(ending)


def read_chunks(source, **options):
    options.setdefault("low_memory", False)
    return pd.read_csv(source, chunksize=CHUNK, encoding="utf-8-sig", encoding_errors="replace", **options)


def to_numbers(table, text_columns=()):
    # Make every column a number, except the listed text columns.
    out = {}
    for column in table.columns:
        values = table[column]
        if column in text_columns:
            out[column] = values.astype(str).to_numpy(dtype=object)
        else:
            numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
            out[column] = np.where(np.isfinite(numbers), numbers, np.nan) + 0.0
    return pd.DataFrame(out)


def to_seconds(text, pattern):
    times = pd.to_datetime(text, format=pattern, errors="coerce")
    return (times - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()


def map_labels(labels, mapping):
    unknown = set(pd.unique(labels)) - set(mapping)
    if unknown:
        raise ValueError("Unknown labels: " + ", ".join(map(str, unknown)))
    return labels.map(mapping).to_numpy(dtype=object)


CIC_IDS = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"]
# In some CIC files these columns hold the raw capture time.
CIC_IDLE = ["Idle Mean", "Idle Std", "Idle Max", "Idle Min"]


# ---------- CSE-CIC-IDS2018 ----------

IDS2018_CLASSES = {
    "Benign": "benign", "Bot": "bot", "Infilteration": "infiltration",
    "DoS attacks-Hulk": "dos", "DoS attacks-SlowHTTPTest": "dos",
    "DoS attacks-GoldenEye": "dos", "DoS attacks-Slowloris": "dos",
    "DDOS attack-HOIC": "ddos", "DDOS attack-LOIC-UDP": "ddos", "DDoS attacks-LOIC-HTTP": "ddos",
    "FTP-BruteForce": "brute_force", "SSH-Bruteforce": "brute_force",
    "Brute Force -Web": "web", "Brute Force -XSS": "web", "SQL Injection": "web",
}


def read_ids2018():
    collector = Collector(limit=20000)
    for path in sorted(glob.glob(os.path.join(FOLDER, "CSE-CIC-IDS2018", "*.csv"))):
        day = os.path.basename(path).split("_")[0]
        for chunk in read_chunks(path):
            chunk = chunk[chunk["Label"] != "Label"]
            seconds = to_seconds(chunk["Timestamp"], "%d/%m/%Y %H:%M:%S")
            # The clock is 12-hour without AM/PM. Hours 1 to 7 are afternoon.
            hour = (seconds % 86400) // 3600
            seconds = np.where(hour < 8, seconds + 12 * 3600, seconds)
            good = (seconds > 1.5e9) & ~np.isnan(seconds)
            chunk, seconds = chunk[good], seconds[good]

            labels = map_labels(chunk["Label"], IDS2018_CLASSES)
            groups = (day + "/" + chunk["Label"]).to_numpy()
            features = chunk.drop(columns=CIC_IDS + ["Label"], errors="ignore")
            collector.add(to_numbers(features), labels, groups, seconds)
    return collector.result()


# ---------- TON_IoT family ----------

TON_CLASSES = {
    "normal": "benign", "benign": "benign", "ddos": "ddos", "dos": "dos",
    "scanning": "recon", "password": "brute_force", "injection": "web", "xss": "web",
    "backdoor": "malware", "ransomware": "malware", "mitm": "mitm",
}


def read_ton_iot():
    collector = Collector()
    archive = find_zip("TON_IoT")
    drop = ["ts", "uid", "src_ip", "src_port", "dst_ip", "dst_port", "label", "type",
            "dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_referrer",
            "http_user_agent", "weird_addl"]
    text = ["proto", "service", "conn_state", "dns_AA", "dns_RD", "dns_RA", "dns_rejected",
            "ssl_version", "ssl_cipher", "ssl_resumed", "ssl_established", "http_method",
            "http_orig_mime_types", "http_resp_mime_types", "weird_name", "weird_notice"]
    numbers = sorted(int(re.findall(r"\d+", m)[0]) for m in archive.namelist())
    for n in numbers:
        for chunk in read_chunks(archive.open(f"Network_dataset_{n}.csv")):
            kind = chunk["type"].astype(str).str.strip().str.lower()
            labels = map_labels(kind, TON_CLASSES)
            features = to_numbers(chunk.drop(columns=drop, errors="ignore"), text)
            collector.add(features, labels, kind.to_numpy(), chunk["ts"].to_numpy())
    return collector.result()


def read_cic_ton_iot():
    collector = Collector()
    mapping = dict(TON_CLASSES)
    # Very few DoS and DDoS flows here, so they share one class.
    mapping.update({"dos": "dos_ddos", "ddos": "dos_ddos"})
    archive = find_zip("CIC-ToN-IoT")
    for chunk in read_chunks(open_member(archive, "CIC-ToN-IoT.csv")):
        kind = chunk["Attack"].str.lower()
        seconds = to_seconds(chunk["Timestamp"], "%d/%m/%Y %I:%M:%S %p")
        features = to_numbers(chunk.drop(columns=CIC_IDS + CIC_IDLE + ["Label", "Attack"]))
        collector.add(features, map_labels(kind, mapping), kind.to_numpy(), seconds)
    return collector.result()


UNSW_CLASSES = {
    "benign": "benign", "exploits": "exploits", "fuzzers": "fuzzers", "generic": "generic",
    "reconnaissance": "recon", "dos": "dos", "analysis": "analysis",
    "backdoor": "malware", "shellcode": "malware", "worms": "malware",
}


def read_netflow(name, mapping):
    # These files have no timestamps and are shuffled, so the order is random.
    collector = Collector()
    rng = np.random.default_rng(1)
    drop = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
            "DNS_QUERY_ID", "Label", "Attack"]
    for chunk in read_chunks(open_member(find_zip(name), name + ".csv")):
        kind = chunk["Attack"].str.lower()
        features = to_numbers(chunk.drop(columns=drop, errors="ignore"))
        collector.add(features, map_labels(kind, mapping), kind.to_numpy(), rng.random(len(chunk)))
    return collector.result()


def read_nf_ton_iot():
    return read_netflow("NF-ToN-IoT", TON_CLASSES)


def read_nf_unsw():
    return read_netflow("NF-UNSW-NB15-v2", UNSW_CLASSES)


# ---------- CICIoMT2024 ----------

def iomt_class(name):
    if name == "Benign":
        return "benign"
    if name.startswith("MQTT"):
        return "mqtt"
    if "DDoS" in name:
        return "ddos"
    if "DoS" in name:
        return "dos"
    if name.startswith("Recon"):
        return "recon"
    if "Spoofing" in name:
        return "spoofing"
    raise ValueError("Unknown label: " + name)


def read_iomt():
    # Keep the official split: official train files come first,
    # official test files come after them.
    collector = Collector(limit=15000)
    collector.limits = {"train|Benign": 50000, "test|Benign": 25000}
    archive = find_zip("CICIoMT2024")
    members = [m for m in archive.namelist() if m.endswith(".csv")]
    members.sort(key=lambda m: ("/test/" in m, int((re.findall(r"(\d+)_", m) or ["0"])[0]), m))
    for position, member in enumerate(members):
        side = "test" if "/test/" in member else "train"
        name = re.sub(r"\d*_(train|test)\.pcap\.csv$", "", os.path.basename(member))
        done = 0
        for chunk in read_chunks(archive.open(member)):
            # IAT behaves like a clock in this dataset, so it is left out.
            features = to_numbers(chunk.drop(columns=["IAT"]))
            order = position * 1e7 + done + np.arange(len(chunk))
            done += len(chunk)
            collector.add(features, [iomt_class(name)] * len(chunk), [side + "|" + name] * len(chunk), order)
    return collector.result()


# ---------- CIC IIoT 2025 ----------

def read_iiot2025():
    # Only the 1-second windows are used. The other windows overlap them.
    collector = Collector(limit=100000)
    archive = find_zip("CIC-IIoT-2025")
    for ending in ["benign_samples_1sec.csv", "attack_samples_1sec.csv"]:
        table = pd.read_csv(open_member(archive, ending), low_memory=False)
        # Windows with no packets and no log messages carry no information.
        table = table[(table["network_packets_all_count"] > 0) | (table["log_messages_count"] > 0)]
        seconds = (pd.to_datetime(table["timestamp_start"], format="ISO8601")
                   - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
        labels = table["label2"].replace({"web": "access", "bruteforce": "access"}).to_numpy()
        columns = [c for c in table.columns if c.startswith(("log_", "network_"))
                   and pd.api.types.is_numeric_dtype(table[c])]
        # All devices of one attack scenario share the same timeline.
        collector.add(to_numbers(table[columns]), labels, table["label4"].to_numpy(), seconds)
    return collector.result()


# ---------- CIC-Darknet2020 ----------

def read_darknet():
    # This dataset has no attacks. Normal traffic counts as benign,
    # and VPN and Tor traffic take the place of attack classes.
    collector = Collector(limit=100000)
    # A few broken lines have too many fields, so they are skipped.
    table = pd.read_csv(open_member(find_zip("CIC-Darknet2020"), "Darknet.CSV"), low_memory=False,
                        on_bad_lines="skip", encoding_errors="replace")
    mapping = {"Non-Tor": "benign", "NonVPN": "benign", "VPN": "vpn", "Tor": "tor"}
    table = table[table["Label"].isin(mapping)]
    seconds = to_seconds(table["Timestamp"], "%d/%m/%Y %I:%M:%S %p")
    groups = (table["Label"] + "/" + table["Label.1"].str.lower()).to_numpy()
    features = to_numbers(table.drop(columns=CIC_IDS + CIC_IDLE + ["Label", "Label.1"]))
    collector.add(features, map_labels(table["Label"], mapping), groups, seconds)
    return collector.result()


# ---------- KDD Cup 1999 ----------

def read_kdd():
    folder = os.path.join(FOLDER, "KDD_Cup_1999")
    with open(os.path.join(folder, "kddcup.names")) as f:
        columns = [line.split(":")[0] for line in f if ":" in line]
    mapping = {"normal": "benign"}
    with open(os.path.join(folder, "training_attack_types")) as f:
        for line in f:
            if line.strip():
                attack, family = line.split()
                # r2l and u2r are rare, so they share one class.
                mapping[attack] = {"r2l": "access", "u2r": "access", "probe": "recon"}.get(family, family)

    collector = Collector()
    done = 0
    for chunk in read_chunks(os.path.join(folder, "kddcup.data.gz"), header=None, names=columns + ["label"]):
        kind = chunk["label"].str.rstrip(".")
        features = to_numbers(chunk[columns], ["protocol_type", "service", "flag"])
        collector.add(features, map_labels(kind, mapping), kind.to_numpy(), done + np.arange(len(chunk)))
        done += len(chunk)
    return collector.result()


# ---------- Edge-IIoTset ----------

# Left out: MITM (broken columns), and DDoS_UDP, DDoS_ICMP and Fingerprinting,
# whose packets are all identical once IDs and counters are removed.
EDGE_CLASSES = {
    "Normal": "benign", "DDoS_TCP": "ddos", "DDoS_HTTP": "ddos",
    "Vulnerability_scanner": "recon", "Port_Scanning": "recon",
    "SQL_injection": "injection", "XSS": "injection", "Uploading": "injection",
    "Backdoor": "malware", "Password": "malware", "Ransomware": "malware",
}

# The authors drop the first 15. The rest are IDs, counters or broken columns.
EDGE_DROP = [
    "frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
    "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",
    "icmp.checksum", "icmp.seq_le", "tcp.ack_raw", "tcp.checksum", "udp.stream",
    "mbtcp.trans_id", "dns.qry.name", "dns.qry.name.len", "mqtt.conack.flags",
    "mqtt.topic", "http.referer", "Attack_label", "Attack_type",
]


def edge_features(chunk):
    chunk = chunk.drop(columns=EDGE_DROP, errors="ignore").copy()
    method = chunk["http.request.method"].astype(str)
    version = chunk["http.request.version"].astype(str)
    chunk["http.request.method"] = np.where(method.isin(["0", "0.0"]), "none",
                                            np.where(method.isin(["GET", "POST"]), method, "other"))
    chunk["http.request.version"] = np.where(version.isin(["0", "0.0"]), "none",
                                             np.where(version.isin(["HTTP/1.1", "HTTP/1.0"]), version, "other"))
    chunk["mqtt.protoname"] = (chunk["mqtt.protoname"] == "MQTT").astype(float)
    return to_numbers(chunk, ["http.request.method", "http.request.version"])


def read_edge():
    collector = Collector()
    archive = find_zip("Edge-IIoTset")
    done = 0
    recording = 0
    last_time = None
    for chunk in read_chunks(open_member(archive, "DNN-EdgeIIoT-dataset.csv"), dtype=str):
        order = done + np.arange(len(chunk))
        done += len(chunk)
        keep = chunk["Attack_type"].isin(EDGE_CLASSES).to_numpy()
        chunk, order = chunk[keep], order[keep]
        if len(chunk) == 0:
            continue

        # Normal traffic is several recordings joined together.
        # A jump of more than 10 minutes starts a new recording.
        kind = chunk["Attack_type"].to_numpy(dtype=object)
        groups = kind.copy()
        normal = kind == "Normal"
        if normal.any():
            clock = chunk["frame.time"].str.strip().str[5:13][normal]
            seconds = pd.to_timedelta(clock).dt.total_seconds().to_numpy()
            before = np.concatenate([[seconds[0] if last_time is None else last_time], seconds[:-1]])
            numbers = recording + np.cumsum(np.abs(seconds - before) > 600)
            groups[normal] = ["Normal" + str(n) for n in numbers]
            recording, last_time = numbers[-1], seconds[-1]

        labels = map_labels(chunk["Attack_type"], EDGE_CLASSES)
        collector.add(edge_features(chunk), labels, groups, order)
    return collector.result()


# ---------- N-BaIoT ----------

def add_in_order(collector, source, label, group):
    done = 0
    for chunk in read_chunks(source):
        # The jitter mean and variance often hold a raw timestamp.
        broken = [c for c in chunk.columns if c.startswith("HH_jit") and not c.endswith("_weight")]
        features = to_numbers(chunk.drop(columns=broken))
        collector.add(features, [label] * len(chunk), [group] * len(chunk), done + np.arange(len(chunk)))
        done += len(chunk)


def read_nbaiot():
    collector = Collector(limit=4000)
    archive = find_zip("N-BaIoT")
    for member in archive.namelist():
        if member.endswith("benign_traffic.csv"):
            collector.limits[member] = 8000
            add_in_order(collector, archive.open(member), "benign", member)
        elif member.endswith(".rar"):
            family = "mirai" if "mirai" in member else "gafgyt"
            with tempfile.TemporaryDirectory() as work:
                packed = os.path.join(work, "attacks.rar")
                with archive.open(member) as source, open(packed, "wb") as target:
                    shutil.copyfileobj(source, target)
                subprocess.run(["tar", "-xf", packed, "-C", work], check=True)
                for path in sorted(glob.glob(os.path.join(work, "**", "*.csv"), recursive=True)):
                    attack = os.path.basename(path)[:-4]
                    # gafgyt tcp and udp look almost the same, so they are merged.
                    if family == "gafgyt" and attack in ("tcp", "udp"):
                        attack = "tcp_udp"
                    add_in_order(collector, path, family + "_" + attack, member + "/" + os.path.basename(path))
    return collector.result()


# name: (reader, how the rows are ordered)
READERS = {
    "CSE-CIC-IDS2018": (read_ids2018, "time"),
    "CICIoMT2024": (read_iomt, "official"),
    "CIC-IIoT-2025": (read_iiot2025, "time"),
    "CIC-Darknet2020": (read_darknet, "time"),
    "TON_IoT": (read_ton_iot, "time"),
    "Edge-IIoTset": (read_edge, "file order"),
    "N-BaIoT": (read_nbaiot, "file order"),
    "KDD_Cup_1999": (read_kdd, "file order"),
    "NF-ToN-IoT": (read_nf_ton_iot, "random"),
    "NF-UNSW-NB15-v2": (read_nf_unsw, "random"),
    "CIC-ToN-IoT": (read_cic_ton_iot, "time"),
}
