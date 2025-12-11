"""
Utility functions for RNN gradient analysis.

This module provides helper functions for data generation, loss computation,
and eigenvalue analysis.
"""

import torch as th
from torch import nn


def generate_batch(seq_len=10, batch_size=1):
    """
    Generate a synthetic batch of sequential data for regression.
    
    The target is computed as the cumulative mean of the input sequence,
    creating a regression task that benefits from sequential modeling.
    
    Args:
        seq_len: Length of the sequence (default: 10)
        batch_size: Number of samples in the batch (default: 1)
    
    Returns:
        data: Input tensor of shape (batch_size, seq_len, 1)
        target: Target tensor of shape (batch_size, seq_len, 1) containing
                cumulative means
    """
    # Generate random input data
    data = th.randn(size=(batch_size, seq_len, 1))
    
    # Compute cumulative sum
    sums = th.cumsum(data, dim=1)
    
    # Compute cumulative mean by dividing by sequence position
    div = (th.arange(seq_len, device=data.device) + 1).unsqueeze(0).unsqueeze(2)
    target = sums / div
    
    return data, target


def loss_fn(pred, y, last_timestep_only=False):
    """
    Compute MSE loss between predictions and targets.
    
    Args:
        pred: Model predictions of shape (batch, seq_len, 1)
        y: Targets of shape (batch, seq_len, 1)
        last_timestep_only: If True, compute loss only for the last timestep.
                           If False, compute loss for all timesteps (default: False)
    
    Returns:
        loss: Scalar MSE loss between pred and true labels
    """
    if last_timestep_only:
        pred = pred[:, -1]
        y = y[:, -1]
    
    loss = nn.MSELoss()(pred, y)
    return loss


def biggest_eig_magnitude(matrix):
    """
    Compute the magnitude of the largest eigenvalue of a square matrix.
    
    This is useful for analyzing gradient flow in RNNs, as the largest
    eigenvalue magnitude determines whether gradients will explode or vanish.
    
    Args:
        matrix: Square tensor representing a matrix
    
    Returns:
        first_eig_magnitude: Scalar magnitude of the largest eigenvalue
    
    Raises:
        AssertionError: If matrix is not square
    """
    height, width = matrix.shape
    if height != width:
        raise ValueError(
            f"Matrix has shape {matrix.shape}, but eigenvalues can only be "
            "computed for square matrices"
        )
    
    # Compute eigenvalues
    eigenvalues = th.linalg.eigvals(matrix)
    
    # Get magnitudes and find the largest
    eig_magnitudes = eigenvalues.abs()
    eig_magnitudes_sorted = sorted([i.item() for i in eig_magnitudes], reverse=True)
    first_eig_magnitude = eig_magnitudes_sorted[0]
    
    return first_eig_magnitude

