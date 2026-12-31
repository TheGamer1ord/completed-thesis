# The simulated attacks used to test the defense.

import torch

from rewards import BENIGN, make_reward_table

POISONED_REWARD = 0.8
SIGN_FLIP_SCALE = 5
UPDATE_SCALE = 5
NOISE_SCALE = 5


def choose_attackers(config, rng):
    # The order is always drawn, so the same seed gives the same clients.
    order = rng.permutation(config.clients)
    if config.attack == "none":
        return []
    return order[:config.attackers].tolist()


def label_flip(y):
    # Every attack record is labelled as benign.
    return torch.full_like(y, BENIGN)


def poisoned_reward_table(num_classes):
    # Calling an attack benign now gives a small positive reward.
    table = make_reward_table(num_classes)
    for c in range(num_classes):
        if c != BENIGN:
            table[c][BENIGN] = POISONED_REWARD
    return table


def sign_flip(update):
    # Send the update in the opposite direction and make it bigger.
    return -SIGN_FLIP_SCALE * update


def scale_update(update):
    # Make the update bigger so it has more influence.
    return UPDATE_SCALE * update


def noise_update(update, rng):
    # Replace the update with random noise of a larger size.
    noise = torch.randn(update.shape, generator=rng)
    return noise / noise.norm() * update.norm() * NOISE_SCALE


def add_trigger(X, columns, value):
    # Write the backdoor trigger into the chosen features.
    X = X.clone()
    X[:, columns] = value
    return X
