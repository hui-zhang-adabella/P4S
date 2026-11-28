"""Federated learning with user-specific differential privacy (Algorithm 1)."""

import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import create_windows
from .discount import discount
from .model import LSTMModel
from .privacy import (
    add_noise_to_data,
    add_noise_to_gradients,
    assign_fixed_epsilons,
    sample_epsilon,
)


def set_seed(seed):
    if seed is None:
        return
    np.random.seed(seed)
    torch.manual_seed(seed)


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def fedavg(state_dicts):
    """Average client parameters element-wise."""
    return {
        key: torch.stack([sd[key] for sd in state_dicts], 0).mean(0)
        for key in state_dicts[0].keys()
    }


def new_model(cfg):
    return LSTMModel(
        input_dim=1, hidden_dim=cfg["hidden_dim"], output_dim=cfg["output_size"]
    ).double()


def local_train(model, loader, cfg, epsilon):
    """Local SGD on one client. Gradient noise is added only if noise_target == 'gradient'."""
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["client_lr"])
    gradient_noise = cfg["noise_target"] == "gradient"
    reset_grads = not cfg.get("accumulate_grads", False)

    model.train()
    for _ in range(cfg["local_epochs"]):
        for batch_x, batch_y in loader:
            if reset_grads:
                optimizer.zero_grad()
            outputs = model(batch_x)
            loss = torch.mean((outputs.view(-1) - batch_y.view(-1)) ** 2)
            loss.backward()
            if gradient_noise:
                add_noise_to_gradients(model, epsilon)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
            optimizer.step()
    return model.state_dict()


def client_epsilon(run, cfg, client_index, fixed_epsilons):
    """Epsilon of one client in the current round.

    In dynamic mode a new epsilon is drawn every time this is called, i.e. once
    per client per round, right before that client's local training.
    """
    mode = cfg["privacy_mode"]
    if mode == "uniform":
        return run.get("epsilon")
    if run.get("probs") is None:  # No-DP baseline inside a mixed experiment
        return None
    if mode == "fixed":
        return fixed_epsilons[client_index]
    if mode == "dynamic":
        return sample_epsilon(run["probs"], cfg["epsilon_values"])
    raise ValueError(f"Unknown privacy_mode: {mode}")


def evaluate(global_model, last_train_windows, test_windows, cfg):
    with torch.no_grad():
        global_model.eval()
        if cfg["eval_mode"] == "last_client_train":
            X, Y = last_train_windows
            pred = global_model(torch.tensor(X, dtype=torch.float64)).numpy()
            return rmse(Y, pred)
        if cfg["eval_mode"] == "all_clients_test":
            scores = []
            for X, Y in test_windows:
                pred = global_model(torch.tensor(X, dtype=torch.float64)).numpy()
                scores.append(rmse(Y, pred))
            return float(np.mean(scores))
    raise ValueError(f"Unknown eval_mode: {cfg['eval_mode']}")


def run_experiment(cfg, clients, results_csv, discounts_csv=None, log=print):
    """Run every setting listed in cfg['runs'] and append RMSE per round to results_csv."""
    num_clients = len(clients)
    win = dict(seq_length=cfg["seq_length"], output_size=cfg["output_size"], stride=cfg["stride"])
    test_windows = [create_windows(test, **win) for _, test in clients]

    with open(results_csv, "w", newline="") as f:
        csv.writer(f).writerow(["Round", "Setting", "RMSE"])
    if discounts_csv:
        with open(discounts_csv, "w", newline="") as f:
            csv.writer(f).writerow(["Round", "Setting", "Client", "Epsilon", "Discount"])

    all_losses = {}
    for run in cfg["runs"]:
        label = run["label"]
        log(f"=== {label}")
        global_model = new_model(cfg)

        fixed_epsilons = None
        if cfg["privacy_mode"] == "fixed" and run.get("probs") is not None:
            fixed_epsilons = assign_fixed_epsilons(run["probs"], cfg["epsilon_values"], num_clients)
            log(f"Assigned epsilons: {fixed_epsilons}")

        losses = []
        for comm_round in range(1, cfg["rounds"] + 1):
            epsilons, client_states = [], []
            for client_index, (train, _) in enumerate(clients):
                eps = client_epsilon(run, cfg, client_index, fixed_epsilons)
                epsilons.append(eps)
                if cfg["noise_target"] == "data":
                    train = add_noise_to_data(train, eps)
                X, Y = create_windows(train, **win)
                dataset = TensorDataset(
                    torch.tensor(X, dtype=torch.float64), torch.tensor(Y, dtype=torch.float64)
                )
                loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

                model = new_model(cfg)
                model.load_state_dict(global_model.state_dict())
                client_states.append(local_train(model, loader, cfg, eps))

            global_model.load_state_dict(fedavg(client_states))
            score = evaluate(global_model, (X, Y), test_windows, cfg)
            losses.append(score)
            log(f"Round {comm_round}, {label}: RMSE {score:.6f}")

            with open(results_csv, "a", newline="") as f:
                csv.writer(f).writerow([comm_round, label, score])
            if discounts_csv:
                with open(discounts_csv, "a", newline="") as f:
                    w = csv.writer(f)
                    for client_id, eps in enumerate(epsilons, start=1):
                        w.writerow([comm_round, label, client_id, eps, discount(eps)])
        all_losses[label] = losses
    return all_losses
