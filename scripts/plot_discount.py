"""Fit and plot the logarithmic discount model, Eq. (1) and Eq. (2) of the paper.

Example
    python scripts/plot_discount.py --bill 66
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p4s.discount import ANCHOR_DISCOUNTS, ANCHOR_EPSILONS, discount, fit_log_discount  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--bill", type=float, default=300 * 0.22,
                        help="original monthly bill in EUR (default: 300 kWh x 0.22 EUR/kWh)")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    a, b = fit_log_discount()
    print(f"Fitted model: d(eps) = {a:.4f} * ln(1 + eps) + ({b:.4f})")
    for eps in ANCHOR_EPSILONS:
        d = discount(eps, a, b)
        print(f"eps = {eps:>2}: discount {d * 100:6.2f}%, bill {args.bill * (1 - d):6.2f} EUR")

    eps_grid = np.linspace(1, 30, 200)
    d_grid = discount(eps_grid, a, b)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps_grid, d_grid * 100, color="red", label="Logarithmic discount")
    ax.scatter(ANCHOR_EPSILONS, ANCHOR_DISCOUNTS * 100, color="black", zorder=5, label="Anchor points")
    ax.set_xlabel("Privacy budget ϵ")
    ax.set_ylabel("Discount (%)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "discount_model.png"), dpi=300)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps_grid, args.bill * (1 - d_grid), color="red")
    ax.set_xlabel("Privacy budget ϵ")
    ax.set_ylabel("Discounted bill (EUR)")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "discounted_bill.png"), dpi=300)
    print(f"Figures saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
