# Building one poisoned copy of a prepared dataset for each attack.
# Only the training records of the attacker clients are changed.

import numpy as np

from attacks import NOISE_SCALE, POISONED_REWARD, SIGN_FLIP_SCALE, UPDATE_SCALE, poisoned_reward_table
from rewards import BENIGN, make_reward_table

TRIGGER_SIZE = 3        # number of features the backdoor changes
TRIGGER_VALUE = 5.0     # value written into those features
BACKDOOR_SHARE = 0.5    # share of the attackers' attack records that get the trigger

# folder name: (attack name used by train.py, description)
ATTACK_FOLDERS = {
    "clean": ("none", "No poisoning"),
    "label_flip": ("label", "All attack records of the attackers are labelled benign"),
    "reward_poison": ("reward", "Calling an attack benign earns +0.8 instead of -2"),
    "sign_flip": ("sign", "The model update is reversed and multiplied by 5"),
    "targeted_label_flip": ("targeted", "Only one attack class is labelled benign"),
    "backdoor": ("backdoor", "A fixed trigger is written into some attack records, which are labelled benign"),
    "reward_scaled": ("reward_scaled", "Reward poisoning, and the update is multiplied by 5"),
    "gaussian_noise": ("noise", "The model update is replaced by random noise"),
}


def make_poisoned(folder, clean, num_classes, rng):
    attack = ATTACK_FOLDERS[folder][0]
    data = dict(clean)
    data["attack"] = np.array(attack)

    y = clean["y_train"]
    is_attacker = np.isin(clean["client_id"], clean["attackers"])
    targets = np.where(is_attacker & (y != BENIGN))[0]

    if attack == "label":
        data["y_train_true"] = y
        data["y_train"] = y.copy()
        data["y_train"][targets] = BENIGN

    elif attack == "targeted":
        # Aim at the attack class the attackers hold most of.
        target_class = int(np.bincount(y[targets], minlength=num_classes).argmax())
        data["y_train_true"] = y
        data["y_train"] = y.copy()
        data["y_train"][targets[y[targets] == target_class]] = BENIGN
        data["target_class"] = np.array(target_class)

    elif attack == "backdoor":
        columns = np.sort(rng.choice(clean["X_train"].shape[1], TRIGGER_SIZE, replace=False))
        chosen = np.sort(rng.choice(targets, max(1, int(len(targets) * BACKDOOR_SHARE)), replace=False))
        X = clean["X_train"].copy()
        X[np.ix_(chosen, columns)] = TRIGGER_VALUE
        data["X_train"] = X
        data["y_train_true"] = y
        data["y_train"] = y.copy()
        data["y_train"][chosen] = BENIGN
        data["poisoned_rows"] = chosen
        data["trigger_columns"] = columns
        data["trigger_value"] = np.array(TRIGGER_VALUE)

    elif attack in ("reward", "reward_scaled"):
        data["poisoned_reward"] = np.array(POISONED_REWARD)
        data["clean_reward_table"] = make_reward_table(num_classes).numpy()
        data["poisoned_reward_table"] = poisoned_reward_table(num_classes).numpy()
        if attack == "reward_scaled":
            data["update_scale"] = np.array(UPDATE_SCALE)

    elif attack == "sign":
        data["sign_flip_scale"] = np.array(SIGN_FLIP_SCALE)

    elif attack == "noise":
        data["noise_scale"] = np.array(NOISE_SCALE)

    return data
