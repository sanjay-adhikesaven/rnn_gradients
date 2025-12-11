"""
Training utilities for RNN and LSTM models.

This module provides functions for training recurrent models on sequential
regression tasks.
"""

import numpy as np
import torch as th
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm

from .models import RecurrentRegressionModel, RNN, LSTM
from .utils import generate_batch, loss_fn


def train(model, optimizer, num_batches, last_timestep_only, seq_len=10, batch_size=32):
    """
    Train a recurrent model on sequential regression data.
    
    Args:
        model: RecurrentRegressionModel to train
        optimizer: PyTorch optimizer
        num_batches: Number of training batches
        last_timestep_only: If True, compute loss only for last timestep
        seq_len: Length of input sequences (default: 10)
        batch_size: Number of samples per batch (default: 32)
    
    Returns:
        losses: List of loss values for each batch
    """
    model.train()
    losses = []
    
    progress_bar = tqdm(range(num_batches))
    for i in progress_bar:
        # Generate batch
        data, labels = generate_batch(seq_len=seq_len, batch_size=batch_size)
        
        # Forward pass
        pred, h = model(data)
        loss = loss_fn(pred, labels, last_timestep_only)
        losses.append(loss.item())

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update progress bar
        if i % 100 == 0:
            avg_loss = np.mean(losses[-10:])
            progress_bar.set_description(f"Batch: {i} Loss: {avg_loss}")
    
    return losses


def train_all(hidden_size, lr, num_batches, last_timestep_only):
    """
    Train multiple model architectures and visualize results.
    
    Trains 1-layer RNN, 1-layer LSTM, 2-layer RNN, and 2-layer LSTM,
    then plots training curves and predictions.
    
    Args:
        hidden_size: Hidden state dimension for all models
        lr: Learning rate for Adam optimizer
        num_batches: Number of training batches per model
        last_timestep_only: If True, compute loss only for last timestep
    
    Returns:
        models: List of trained models
        losses: List of loss histories for each model
    """
    input_size = 1
    
    # Initialize models
    rnn_1_layer = RecurrentRegressionModel(RNN(input_size, hidden_size, 1))
    lstm_1_layer = RecurrentRegressionModel(LSTM(input_size, hidden_size, 1))
    rnn_2_layer = RecurrentRegressionModel(RNN(input_size, hidden_size, 2))
    lstm_2_layer = RecurrentRegressionModel(LSTM(input_size, hidden_size, 2))
    
    models = [rnn_1_layer, lstm_1_layer, rnn_2_layer, lstm_2_layer]
    model_names = ['rnn_1_layer', 'lstm_1_layer', 'rnn_2_layer', 'lstm_2_layer']

    # Train each model
    losses = []
    for model in models:
        optimizer = optim.Adam(model.parameters(), lr=lr)
        loss_history = train(model, optimizer, num_batches, last_timestep_only)
        losses.append(loss_history)

    # Visualize training curves
    fig, ax1 = plt.subplots(1)
    for loss in losses:
        ax1.plot(loss)
    ax1.legend(model_names)
    ax1.set_xlabel('Batch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Curves')
    plt.show()

    # Visualize predictions
    batch_size = 4
    x, y = generate_batch(seq_len=10, batch_size=batch_size)
    preds_list = [model(x)[0] for model in models]
    
    for i in range(batch_size):
        fig, ax1 = plt.subplots(1)
        ax1.plot(x[i, :, 0].detach().cpu().numpy(), label='x')
        
        if last_timestep_only:
            ax1.plot(
                np.arange(10),
                [y[i, -1].item()] * 10,
                'bo',
                label='y'
            )
        else:
            ax1.plot(y[i, :, 0].detach().cpu().numpy(), 'bo', label='y')
        
        for name, pred in zip(model_names, preds_list):
            if last_timestep_only:
                ax1.plot(
                    np.arange(10),
                    [pred[i, -1, 0].detach().cpu().numpy()] * 10,
                    label=name
                )
            else:
                ax1.plot(
                    pred[i, :, 0].detach().cpu().numpy(),
                    label=name
                )
        
        ax1.legend(['x', 'y'] + model_names)
        ax1.set_xlabel('Timestep')
        ax1.set_ylabel('Value')
        ax1.set_title(f'Sample {i+1} Predictions')
        plt.show()
    
    return models, losses

