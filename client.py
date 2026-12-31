# One client. It trains a copy of the global model on its own data.

import torch
import torch.nn.functional as F

from model import get_weights


class Client:
    def __init__(self, X, y, reward_table, config, seed):
        self.X = X
        self.y = y
        self.reward_table = reward_table
        self.config = config
        self.rng = torch.Generator().manual_seed(seed)

        # Sort the rows by class so we can sample classes evenly.
        groups = []
        for c in torch.unique(y):
            groups.append(torch.where(y == c)[0])
        self.sorted_rows = torch.cat(groups)
        self.group_size = torch.tensor([len(g) for g in groups])
        self.group_start = torch.cumsum(self.group_size, 0) - self.group_size

        # Replay buffer. It is kept between rounds.
        self.buffer_rows = torch.zeros(config.buffer, dtype=torch.long)
        self.buffer_actions = torch.zeros(config.buffer, dtype=torch.long)
        self.buffer_rewards = torch.zeros(config.buffer)
        self.buffer_size = 0
        self.buffer_pos = 0

    def balanced_batch(self):
        n = self.config.batch
        group = torch.randint(len(self.group_size), (n,), generator=self.rng)
        size = self.group_size[group]
        offset = (torch.rand(n, generator=self.rng) * size).long()
        offset = torch.minimum(offset, size - 1)
        return self.sorted_rows[self.group_start[group] + offset]

    def choose_actions(self, model, rows, explore):
        # Usually take the best action, sometimes a random one.
        n = len(rows)
        num_actions = self.reward_table.shape[1]
        with torch.no_grad():
            actions = model(self.X[rows]).argmax(dim=1)

        is_random = torch.rand(n, generator=self.rng) < explore
        random_actions = torch.randint(num_actions, (n,), generator=self.rng)
        return torch.where(is_random, random_actions, actions)

    def remember(self, rows, actions, rewards):
        n = len(rows)
        slots = (self.buffer_pos + torch.arange(n)) % self.config.buffer
        self.buffer_rows[slots] = rows
        self.buffer_actions[slots] = actions
        self.buffer_rewards[slots] = rewards
        self.buffer_pos = (self.buffer_pos + n) % self.config.buffer
        self.buffer_size = min(self.buffer_size + n, self.config.buffer)

    def learn(self, model, optimizer):
        n = self.config.batch
        sample = torch.randint(self.buffer_size, (n,), generator=self.rng)
        rows = self.buffer_rows[sample]
        actions = self.buffer_actions[sample]
        rewards = self.buffer_rewards[sample]

        q_values = model(self.X[rows])
        chosen_q = q_values[torch.arange(n), actions]

        # Discount is 0, so the target is just the reward.
        loss = F.smooth_l1_loss(chosen_q, rewards)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def train(self, model, explore):
        # Returns how much the weights changed.
        start = get_weights(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.lr)

        for step in range(self.config.steps):
            rows = self.balanced_batch()
            actions = self.choose_actions(model, rows, explore)
            rewards = self.reward_table[self.y[rows], actions]
            self.remember(rows, actions, rewards)
            self.learn(model, optimizer)

        return get_weights(model) - start
