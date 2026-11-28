"""Data loading and windowing for the Portuguese residential consumption dataset."""

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def client_file_paths(data_dir, num_clients):
    """Return the CSV paths Consumer1.csv ... Consumer{num_clients}.csv."""
    return [os.path.join(data_dir, f"Consumer{i}.csv") for i in range(1, num_clients + 1)]


def load_client_series(file_path, train_end, test_start):
    """Load one household and min-max scale it to [0, 1].

    The scaler is fitted on the training period only and then applied to the
    test period. Returns two arrays of shape (T, 1).
    """
    df = pd.read_csv(file_path, parse_dates=True, index_col=0)
    df.index = pd.to_datetime(df.index)
    train_df = df.loc[:train_end]
    test_df = df.loc[test_start:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_df)
    test_scaled = scaler.transform(test_df)
    return train_scaled, test_scaled


def create_windows(data, seq_length=96, output_size=96, stride=96):
    """Cut a series into (input day, next day) pairs.

    With 15-minute data, seq_length = output_size = 96 means one day of history
    is used to predict the following day. Windows start every `stride` steps
    (one day by default, so the input windows do not overlap).

    Returns X with shape (N, seq_length, 1) and Y with shape (N, output_size, 1).
    """
    look_back = seq_length + output_size
    X, Y = [], []
    for i in range(0, len(data) - look_back + 1, stride):
        end_ix = i + seq_length
        out_end_ix = end_ix + output_size
        if out_end_ix <= len(data):
            X.append(data[i:end_ix])
            Y.append(data[end_ix:out_end_ix])
    return np.array(X), np.array(Y)


def load_all_clients(data_dir, num_clients, train_end, test_start):
    """Load and scale every household once. Returns a list of (train, test) arrays."""
    clients = []
    for path in client_file_paths(data_dir, num_clients):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{path} not found. See data/README.md for how to prepare the dataset."
            )
        clients.append(load_client_series(path, train_end, test_start))
    return clients
