# The Q-network. It gives one score for each class (action).

import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


class QNet(nn.Module):
    def __init__(self, num_features, num_classes, hidden1=128, hidden2=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
        )
        # The head must be the last layer. server.py depends on that.
        self.head = nn.Linear(hidden2, num_classes)

    def forward(self, x):
        x = self.body(x)
        return self.head(x)


def get_weights(model):
    # Put all the weights of the model into one long vector.
    return parameters_to_vector(model.parameters()).detach().clone()


def set_weights(model, weights):
    # Copy a long vector back into the model.
    vector_to_parameters(weights.clone(), model.parameters())
