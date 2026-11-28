"""Run one P4S experiment from a YAML config.

Example
    python run_experiment.py --config configs/fig4_data_noise.yaml
    python run_experiment.py --config configs/fig5_user_specific.yaml --rounds 5 --num-clients 10
"""

import argparse
import datetime
import os

import yaml

from p4s.data import load_all_clients
from p4s.federated import run_experiment, set_seed
from p4s.plotting import plot_loss_curves

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(path, overrides):
    with open(os.path.join(HERE, "configs", "default.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(path) as f:
        cfg.update(yaml.safe_load(f))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", dest="data_dir")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--num-clients", dest="num_clients", type=int)
    parser.add_argument("--eval-mode", dest="eval_mode", choices=["last_client_train", "all_clients_test"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", dest="output_dir")
    args = vars(parser.parse_args())
    cfg = load_config(args.pop("config"), args)

    set_seed(cfg["seed"])
    os.makedirs(cfg["output_dir"], exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    prefix = os.path.join(cfg["output_dir"], f"{cfg['experiment']}_{stamp}")

    with open(f"{prefix}_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    clients = load_all_clients(cfg["data_dir"], cfg["num_clients"], cfg["train_end"], cfg["test_start"])
    results_csv = f"{prefix}_rmse.csv"
    discounts_csv = f"{prefix}_discounts.csv" if cfg["record_discounts"] else None
    run_experiment(cfg, clients, results_csv, discounts_csv)

    plot_cfg = cfg.get("plot", {})
    fig_path = plot_loss_curves(results_csv, cfg["runs"], f"{prefix}.png", **plot_cfg)
    print(f"Results: {results_csv}\nFigure:  {fig_path}")


if __name__ == "__main__":
    main()
