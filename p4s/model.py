"""LSTM load forecasting model."""

from torch import nn


class LSTMModel(nn.Module):
    """One-layer LSTM followed by a linear layer that outputs the next 96 steps."""

    def __init__(self, input_dim=1, hidden_dim=50, output_dim=96):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.linear(lstm_out[:, -1, :])
