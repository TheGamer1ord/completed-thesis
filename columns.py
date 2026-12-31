# Which columns of the CICIoT2023 files are used, and how labels become classes.

CLASS_NAMES = ["benign", "ddos", "dos", "malware", "recon", "spoofing", "access"]

WEB_AND_BRUTE_FORCE = [
    "DICTIONARYBRUTEFORCE", "BROWSERHIJACKING", "SQLINJECTION",
    "COMMANDINJECTION", "BACKDOOR_MALWARE", "XSS", "UPLOADING_ATTACK",
]

# These 7 inputs follow the age of the capture, so the benchmark leaves them out.
CHAIN_DRIFT = [
    "flow_pkts_fwd_cum", "flow_pkts_bwd_cum",
    "flow_payload_fwd_cum", "flow_payload_bwd_cum",
    "id_ttl_dev_share", "pair_dst_never_active", "pair_src_darknet_share_60s",
]

IDENTIFIERS = ["record_id", "capture", "piece"]

LABEL_COLUMNS = [
    "attacker_involved", "relayed_pkts", "own_pkts", "attack_pkt_share",
    "att_peer_pkts_s", "label_rule", "label", "label_capture",
    "r2_window_match", "r2_record_match", "att_peer_pkts_11s",
    "peer_attacked_5s", "attack_response", "attack_response_udp",
    "n_attackers_1s", "n_attackers_10s", "label_behaviour",
    "victim_effect", "target_under_attack", "attacker_background",
    "background_service",
]

SAMPLING_COLUMNS = [
    "split", "sample_weight", "history_s", "history_incomplete",
    "refs_incomplete", "lookahead_s", "lookahead_incomplete",
    "resp_lookback_s", "chain_id", "chain_age_s", "minute",
    "binding_known_share", "release",
]


def is_analysis_column(name):
    # Capture-wide statistics are not model inputs.
    if name.startswith("st_") or name.startswith("ctx_all_"):
        return True
    return name == "id_dns_answer_changed_chain"


def get_feature_names(header):
    skip = set(IDENTIFIERS + LABEL_COLUMNS + SAMPLING_COLUMNS + CHAIN_DRIFT)
    names = []
    for name in header:
        if name not in skip and not is_analysis_column(name):
            names.append(name)
    if len(names) != 202:
        raise ValueError("Expected 202 features, found " + str(len(names)))
    return names


def class_id(label):
    label = label.upper()
    if label == "BENIGN":
        return 0
    if label.startswith("DDOS-"):
        return 1
    if label.startswith("DOS-"):
        return 2
    if label.startswith("MIRAI-"):
        return 3
    if label.startswith("RECON-") or label == "VULNERABILITYSCAN":
        return 4
    if label in ("DNS_SPOOFING", "MITM-ARPSPOOFING"):
        return 5
    if label in WEB_AND_BRUTE_FORCE:
        return 6
    raise ValueError("Unknown label: " + label)
