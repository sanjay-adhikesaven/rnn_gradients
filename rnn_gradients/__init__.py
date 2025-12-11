"""
RNN and Gradient Analysis Package

This package provides implementations of RNN and LSTM layers, along with
utilities for analyzing gradient flow through recurrent networks.
"""

from .models import (
    RNNLayer,
    LSTMLayer,
    RNN,
    LSTM,
    RecurrentRegressionModel,
)
from .utils import generate_batch, loss_fn, biggest_eig_magnitude
from .visualization import GradientVisualizer
from .training import train, train_all

__all__ = [
    "RNNLayer",
    "LSTMLayer",
    "RNN",
    "LSTM",
    "RecurrentRegressionModel",
    "generate_batch",
    "loss_fn",
    "biggest_eig_magnitude",
    "GradientVisualizer",
    "train",
    "train_all",
]

