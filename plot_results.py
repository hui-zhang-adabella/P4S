"""Re-plot a results CSV with the styling of a given config.

Example
    python plot_results.py --config configs/fig4_data_noise.yaml \
        --csv results/fig4_data_noise_2024-05-21-10-11-48_rmse.csv --out figures/fig4.pdf
"""

import argparse

import yaml

from p4s.plotting import plot_loss_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True, help="output image, e.g. figures/fig4.pdf")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    plot_loss_curves(args.csv, cfg["runs"], args.out, **cfg.get("plot", {}))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
