"""Gaussian noise mechanisms and user-specific privacy level assignment.

The noise standard deviation is 1 / epsilon, so a smaller epsilon (stronger
privacy) adds more noise.
"""

import numpy as np
import torch


def add_noise_to_data(data, epsilon):
    """Add N(0, (1/epsilon)^2) noise to a (scaled) local time series."""
    if epsilon is None:
        return data
    noise = np.random.normal(loc=0.0, scale=1.0 / epsilon, size=data.shape)
    return data + noise


def add_noise_to_gradients(model, epsilon):
    """Add N(0, (1/epsilon)^2) noise to every parameter gradient in place."""
    if epsilon is None:
        return
    for param in model.parameters():
        if param.grad is not None:
            noise = torch.normal(mean=0.0, std=1.0 / epsilon, size=param.grad.size())
            param.grad += noise.to(param.grad.dtype)


def assign_fixed_epsilons(probabilities, epsilon_values, num_clients):
    """Give each client one epsilon for the whole training run.

    The number of clients per epsilon is int(p * num_clients). Any clients left
    over get the first epsilon value. The assignment is then shuffled.
    Used for the user-specific privacy experiment (Fig. 5).
    """
    counts = [int(p * num_clients) for p in probabilities]
    epsilons = []
    for eps, count in zip(epsilon_values, counts):
        epsilons.extend([eps] * count)
    while len(epsilons) < num_clients:
        epsilons.append(epsilon_values[0])
    np.random.shuffle(epsilons)
    return epsilons


def sample_epsilon(probabilities, epsilon_values):
    """Draw one epsilon for one client in one round (dynamic adjustment, Figs. 6 and 7)."""
    return np.random.choice(epsilon_values, p=probabilities)
