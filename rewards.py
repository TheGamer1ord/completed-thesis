# The reward table.
# table[true_class][chosen_class] is the reward for that choice.

import torch

BENIGN = 0

CORRECT = 1.0
MISSED_ATTACK = -2.0
FALSE_ALARM = -1.0
WRONG_ATTACK = -0.5


def make_reward_table(num_classes):
    table = torch.full((num_classes, num_classes), WRONG_ATTACK)

    for c in range(num_classes):
        if c != BENIGN:
            table[BENIGN][c] = FALSE_ALARM
            table[c][BENIGN] = MISSED_ATTACK
        table[c][c] = CORRECT

    return table
