# The server combines the client updates into the new global model.
#
# fedavg       : plain average of all clients
# misscheck    : trust based on how many attacks a client calls benign
# fedqcheck    : trust based on Q-value error, one score per client
# fedqcheck_a  : same, but the last layer has one score per action

import torch
import torch.nn.functional as F

from model import get_weights, set_weights
from rewards import BENIGN, make_reward_table

START_TRUST = 0.5
TRUST_UP = 0.1
TRUST_DOWN = 0.5
MIN_MAD = 0.01


def clip_updates(updates):
    # Shrink any update that is bigger than the median update.
    sizes = updates.norm(dim=1)
    limit = sizes.median()
    scale = (limit / sizes).clamp(max=1)
    return updates * scale.unsqueeze(1)


def direction_score(updates):
    # 1 if the update points the usual way, 0 if it points the other way.
    middle = updates.median(dim=0).values
    cos = F.cosine_similarity(updates, middle.unsqueeze(0)).clamp(min=0)
    return (cos / cos.median().clamp(min=1e-9)).clamp(max=1)


def error_score(errors):
    # 1 for a normal error. It drops towards 0 when the error is unusually high.
    median = errors.median(dim=0).values
    mad = (errors - median).abs().median(dim=0).values
    mad = (1.4826 * mad).clamp(min=MIN_MAD)
    too_high = ((errors - median) / mad - 1).clamp(min=0)
    return torch.exp(-too_high)


def update_trust(trust, score):
    # Trust goes down fast and comes back up slowly.
    rate = torch.where(score >= trust, TRUST_UP, TRUST_DOWN)
    return trust + rate * (score - trust)


def trust_to_weights(trust):
    # Drop clients below half the median trust, then make the weights sum to 1.
    limit = 0.5 * trust.median(dim=0).values
    weights = trust * (trust >= limit)
    return weights / weights.sum(dim=0).clamp(min=1e-9)


class Server:
    def __init__(self, model, probe_data, config):
        self.model = model
        self.X_probe, self.y_probe = probe_data
        self.method = config.method
        self.num_classes = model.head.out_features
        self.reward_table = make_reward_table(self.num_classes)

        self.trust = torch.full((config.clients,), START_TRUST)
        self.action_trust = torch.full((config.clients, self.num_classes), START_TRUST)
        self.used = torch.ones(config.clients, dtype=torch.bool)

        # For every number in the last layer, note which action it belongs to.
        inputs_per_action = model.head.in_features
        actions = torch.arange(self.num_classes)
        weight_actions = actions.repeat_interleave(inputs_per_action)
        self.head_actions = torch.cat([weight_actions, actions])

    def check_clients(self, old_weights, updates):
        # Try each client's model on the clean probe data.
        target = self.reward_table[self.y_probe]
        is_attack = self.y_probe != BENIGN
        q_errors = []
        miss_rates = []

        for update in updates:
            set_weights(self.model, old_weights + update)
            q_values = self.model(self.X_probe)

            q_errors.append((q_values - target).abs().mean(dim=0))
            predictions = q_values[is_attack].argmax(dim=1)
            miss_rates.append((predictions == BENIGN).float().mean())

        return torch.stack(q_errors), torch.stack(miss_rates)

    @torch.no_grad()
    def combine(self, updates):
        old_weights = get_weights(self.model)
        updates = torch.stack(updates)

        if self.method == "fedavg":
            set_weights(self.model, old_weights + updates.mean(dim=0))
            return

        updates = clip_updates(updates)
        direction = direction_score(updates)
        q_errors, miss_rates = self.check_clients(old_weights, updates)

        if self.method == "misscheck":
            errors = miss_rates
        else:
            errors = q_errors.mean(dim=1)

        self.trust = update_trust(self.trust, direction * error_score(errors))
        weights = trust_to_weights(self.trust)
        self.used = weights > 0
        step = weights @ updates

        if self.method == "fedqcheck_a":
            scores = direction.unsqueeze(1) * error_score(q_errors)
            self.action_trust = update_trust(self.action_trust, scores)
            action_weights = trust_to_weights(self.action_trust)

            head_size = len(self.head_actions)
            head_weights = action_weights[:, self.head_actions]
            step[-head_size:] = (head_weights * updates[:, -head_size:]).sum(dim=0)

        set_weights(self.model, old_weights + step)
