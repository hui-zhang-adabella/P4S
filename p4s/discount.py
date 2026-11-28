"""Logarithmic discount model ("smart price").

    d(epsilon) = A * ln(1 + epsilon) + B
    B_d        = B_original * (1 - d(epsilon))

A and B are obtained by a least-squares fit of d against ln(1 + epsilon) on
anchor points that map privacy budgets to discount percentages.
"""

import numpy as np

# Anchor points used to fit the constants reported in the paper (Eq. 1).
# Table I of the paper lists the first four of them.
ANCHOR_EPSILONS = np.array([1, 5, 7, 10, 15, 20])
ANCHOR_DISCOUNTS = np.array([0, 10, 15, 20, 24, 27]) / 100

# Constants of Eq. (1), rounded to four decimals.
A = 0.1180
B = -0.0914


def fit_log_discount(epsilons=ANCHOR_EPSILONS, discounts=ANCHOR_DISCOUNTS):
    """Fit d(epsilon) = a * ln(1 + epsilon) + b. Returns (a, b)."""
    a, b = np.polyfit(np.log1p(epsilons), discounts, 1)
    return a, b


def discount(epsilon, a=A, b=B):
    """Discount fraction for a privacy budget epsilon (None means no data sharing, no discount)."""
    if epsilon is None:
        return 0.0
    return a * np.log1p(epsilon) + b


def discounted_bill(original_bill, epsilon, a=A, b=B):
    """Bill after applying the privacy discount, Eq. (2)."""
    return original_bill * (1 - discount(epsilon, a, b))
