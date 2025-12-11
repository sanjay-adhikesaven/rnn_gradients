"""
Gradient visualization utilities for RNN analysis.

This module provides tools for visualizing gradient flow through RNN and LSTM
networks, helping to understand vanishing and exploding gradient problems.
"""

import copy
import numpy as np
import torch as th
import matplotlib.pyplot as plt
from ipywidgets import interactive, widgets, Layout

from .models import RecurrentRegressionModel, RNNLayer
from .utils import generate_batch, biggest_eig_magnitude, loss_fn


class GradientVisualizer:
    """
    Interactive visualization tool for analyzing gradient flow in RNNs.
    
    Provides real-time plots showing how hidden state norms and gradients
    change as network weights are scaled, helping to understand vanishing
    and exploding gradient phenomena.
    
    Attributes:
        rnn: The RNN or LSTM module to visualize
        last_timestep_only: Whether to compute loss for all timesteps or only the last
        model: RecurrentRegressionModel wrapping the RNN
        original_weights: Deep copy of original RNN weights for resetting
        x: Input batch for visualization
        y: Target batch for visualization
        fig: Matplotlib figure for plots
        plots: List of plot objects for updating
    """
    
    def __init__(self, rnn, last_timestep_only):
        """
        Initialize the gradient visualizer.
        
        Args:
            rnn: RNN or LSTM module to visualize
            last_timestep_only: Boolean indicating whether to compute loss
                               for all timesteps or only the last
        """
        self.rnn = rnn
        self.last_timestep_only = last_timestep_only
        self.model = RecurrentRegressionModel(rnn)
        self.original_weights = copy.deepcopy(rnn.state_dict())

        # Generate a single batch to be used repeatedly
        self.x, self.y = generate_batch(seq_len=10)
        x_values = np.round(self.x[0, :, 0].detach().cpu().numpy(), 2)
        y_values = np.round(self.y.squeeze().detach().cpu().numpy(), 2)
        print(f'Data point: x={x_values}, y={y_values}')

    def plot_visuals(self):
        """
        Generate plots which will be updated in realtime.
        
        Returns:
            plt_1: Plot object for RNN outputs
            plt_2: Plot object for gradients
            fig: Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2)
        
        # Plot 1: RNN Outputs (hidden state norms)
        ax1.set_title('RNN Outputs')
        ax1.set_xlabel('Unroll Timestep')
        ax1.set_ylabel('Hidden State Norm')
        ax1.set_ylim(-1, 5)
        plt_1 = ax1.plot(np.arange(1, 11), np.zeros(10) + 1)  # placeholder values
        plt_1 = plt_1[0]

        # Plot 2: Gradients
        ax2.set_title('Gradients')
        ax2.set_xlabel('Unroll Timestep')
        ax2.set_ylabel('RNN dLoss/d a_t Gradient Magnitude')
        ax2.set_ylim((10**-6, 1e5))
        ax2.set_yscale('log')
        # X-axis labels are reversed since gradient flow is from later to earlier layers
        ax2.set_xticks(np.arange(10), np.arange(10, 0, -1))
        plt_2 = ax2.plot(np.arange(10), np.arange(10) + 1)  # placeholder values
        plt_2 = plt_2[0]
        
        self.fig = fig
        self.plots = [plt_1, plt_2]
        return plt_1, plt_2, fig

    def update_plots(self, weight_val=0, bias_val=0):
        """
        Main update function for interactive plot.
        
        Scales RNN weights and biases, then updates the visualization with
        new hidden state norms and gradients.
        
        Args:
            weight_val: Scaling factor for weight matrices
            bias_val: Scaling factor for bias vectors
        """
        # Scale the original RNN weights by constants
        w_dict = copy.deepcopy(self.original_weights)
        
        for key in w_dict.keys():
            if 'weight' in key:
                w_dict[key][:] *= weight_val
            elif 'bias' in key:
                w_dict[key][:] *= bias_val
        
        self.rnn.load_state_dict(w_dict)

        # Compute eigenvalue for RNNs (not applicable to LSTMs)
        if isinstance(self.rnn, RNNLayer):
            # Extract the weight matrix affecting hidden-to-hidden transitions
            h_len, h_i_len = self.rnn.w.weight.shape  # (hidden_size, input_size + hidden_size)
            W = self.rnn.w.weight[:, -h_len:]  # Only keep hidden-to-hidden portion
            biggest_eig = biggest_eig_magnitude(W)
            print(f' Biggest eigenvalue magnitude: {biggest_eig:.3}')

        # Run model forward pass
        pred, h = self.model(self.x)
        loss = loss_fn(pred, self.y, self.last_timestep_only)
        n_steps = len(h[0])

        plt_1, plt_2 = self.plots

        # Plot the hidden state magnitude
        max_h = th.linalg.norm(h[0], dim=-1).detach().cpu().numpy()
        print('Max H', ' '.join([f'{num:.3}' for num in max_h]))
        plt_1.set_data(np.arange(1, n_steps + 1), np.array(max_h))
        
        # Compute gradients for loss with respect to stored hidden states
        # Gradients are plotted backward since we go from later layers to earlier
        grads = [
            th.linalg.norm(num).item()
            for num in th.autograd.grad(loss, self.rnn.h_list)
        ][::-1]
        print('gradients d Loss/d h_t', ' '.join([f'{num:.3}' for num in grads]))
        
        # Add 1e-6 to avoid errors for gradients near 0
        plt_2.set_data(np.arange(n_steps), np.array(grads) + 1e-6)
        self.fig.canvas.draw_idle()

    def create_visualization(self):
        """
        Create interactive visualization with sliders.
        
        Returns:
            ip: Interactive widget with sliders for weight and bias scaling
        """
        self.plot_visuals()
        ip = interactive(
            self.update_plots,
            weight_val=widgets.FloatSlider(
                value=0, min=-5, max=5, step=0.05,
                description="weight_scale",
                layout=Layout(width='100%')
            ),
            bias_val=widgets.FloatSlider(
                value=0, min=-5, max=5, step=0.05,
                description="bias_scale",
                layout=Layout(width='100%')
            ),
        )
        return ip

