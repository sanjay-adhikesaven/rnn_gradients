"""
RNN and LSTM Model Implementations

This module contains implementations of RNN and LSTM layers, including
single-layer and multi-layer variants, as well as a regression model wrapper.
"""

import torch as th
from torch import nn


class RNNLayer(nn.Module):
    """
    Single-layer RNN implementation.
    
    Implements a basic RNN layer that processes sequential data by maintaining
    a hidden state that is updated at each timestep.
    
    Attributes:
        input_size: Input feature dimension
        hidden_size: Hidden state size (also output feature dimension)
        nonlinearity: Activation function applied to RNN output
        w: Linear layer combining input and hidden state
    """
    
    def __init__(self, input_size, hidden_size, nonlinearity=th.tanh):
        """
        Initialize a single RNN layer.
        
        Args:
            input_size: Data input feature dimension
            hidden_size: RNN hidden state size (also the output feature dimension)
            nonlinearity: Nonlinearity applied to the RNN output (default: tanh)
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.nonlinearity = nonlinearity
        
        # Single linear layer combining input and hidden state
        self.w = nn.Linear(input_size + hidden_size, hidden_size, bias=True)

    def forward(self, x):
        """
        RNN forward pass.
        
        Args:
            x: Input tensor of shape (B, seq_len, input_size)
        
        Returns:
            all_h: Tensor of shape (B, seq_len, hidden_size) containing
                   hidden states produced for each timestep
            last_h: Hidden state from the last timestep of shape (B, hidden_size)
        """
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        h_list = []
        
        # Initialize hidden state with zeros
        h_i = th.zeros((batch_size, self.hidden_size), dtype=x.dtype, device=x.device)
        
        # Roll out the RNN over the sequence
        for i in range(seq_len):
            # Concatenate input and hidden state
            combined = th.cat([x[:, i], h_i], dim=1)
            # Apply linear transformation and nonlinearity
            h_i = self.nonlinearity(self.w(combined))
            h_list.append(h_i)
        
        # Store hidden states for gradient analysis
        self.store_h_for_grad(h_list)
        
        # Stack all hidden states
        all_h = th.stack(h_list, dim=1)
        last_h = h_i
        
        return all_h, last_h
    
    def store_h_for_grad(self, h_list):
        """
        Store hidden states and enable gradient computation for all elements.
        
        Args:
            h_list: List of hidden state tensors
        """
        for h in h_list:
            h.retain_grad()
        self.h_list = h_list


class LSTMLayer(nn.Module):
    """
    Single-layer LSTM implementation.
    
    Implements a Long Short-Term Memory (LSTM) layer that processes sequential
    data using both hidden and cell states to better handle long-term dependencies.
    
    Attributes:
        input_size: Input feature dimension
        hidden_size: Hidden state size (also output feature dimension)
        w: Linear layer for computing all LSTM gates
    """
    
    def __init__(self, input_size, hidden_size):
        """
        Initialize a single LSTM layer.
        
        Args:
            input_size: Data input feature dimension
            hidden_size: LSTM hidden state size (also the output feature dimension)
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Single linear layer computing all four gates: input, forget, output, gate
        self.w = nn.Linear(input_size + hidden_size, hidden_size * 4, bias=True)

    def forward(self, x):
        """
        LSTM forward pass.
        
        Args:
            x: Input tensor of shape (B, seq_len, input_size)
        
        Returns:
            all_h: Tensor of shape (B, seq_len, hidden_size) containing
                   hidden states produced for each timestep
            (h_last, c_last): Tuple of hidden and cell states from the last timestep,
                            each of shape (B, hidden_size)
        """
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        h_list = []
        
        # Initialize hidden and cell states with zeros
        h_i = th.zeros((batch_size, self.hidden_size), dtype=x.dtype, device=x.device)
        c_i = th.zeros((batch_size, self.hidden_size), dtype=x.dtype, device=x.device)
        
        # Roll out the LSTM over the sequence
        for i in range(seq_len):
            # Concatenate input and hidden state
            combined = th.cat([x[:, i], h_i], dim=1)
            
            # Compute all gates at once
            gates = self.w(combined)
            
            # Split into input, forget, output, and gate components
            input_gate = gates[:, :self.hidden_size]
            forget_gate = gates[:, self.hidden_size:2*self.hidden_size]
            output_gate = gates[:, 2*self.hidden_size:3*self.hidden_size]
            gate = gates[:, 3*self.hidden_size:]
            
            # Update cell state: forget * old_cell + input * new_candidate
            c_i = th.sigmoid(forget_gate) * c_i + th.sigmoid(input_gate) * th.tanh(gate)
            
            # Update hidden state: output * tanh(cell)
            h_i = th.sigmoid(output_gate) * th.tanh(c_i)
            
            h_list.append(h_i)
        
        # Store hidden states for gradient analysis
        self.store_h_for_grad(h_list)
        
        # Stack all hidden states
        all_h = th.stack(h_list, dim=1)
        h_last, c_last = h_i, c_i
        
        return all_h, (h_last, c_last)

    def store_h_for_grad(self, h_list):
        """
        Store hidden states and enable gradient computation for all elements.
        
        Args:
            h_list: List of hidden state tensors
        """
        for h in h_list:
            h.retain_grad()
        self.h_list = h_list


class RecurrentRegressionModel(nn.Module):
    """
    Regression model wrapper for RNN/LSTM networks.
    
    Takes a recurrent network (RNN or LSTM) and adds a linear output layer
    for regression tasks.
    
    Attributes:
        recurrent_net: The underlying RNN or LSTM network
        output_dim: Output feature dimension
        output_layer: Linear layer mapping hidden states to output
    """
    
    def __init__(self, recurrent_net, output_dim=1):
        """
        Initialize a simple RNN regression model.
        
        Args:
            recurrent_net: An RNN or LSTM (single or multi layer)
            output_dim: Feature dimension of the output (default: 1)
        """
        super().__init__()
        self.recurrent_net = recurrent_net
        self.output_dim = output_dim
        
        # Linear layer mapping hidden states to output
        self.output_layer = nn.Linear(recurrent_net.hidden_size, output_dim)

    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, seq_len, input_size)
        
        Returns:
            out: Predictions of shape (B, seq_len, self.output_dim)
            all_h: Tensor of shape (B, seq_len, hidden_size) containing
                   hidden states produced for each timestep
        """
        all_h, _ = self.recurrent_net(x)
        out = self.output_layer(all_h)
        return out, all_h


class RNN(nn.Module):
    """
    Multi-layer RNN implementation.
    
    Stacks multiple RNNLayer instances to create a deep RNN network.
    
    Attributes:
        input_size: Input feature dimension
        hidden_size: Hidden state size (also output feature dimension)
        num_layers: Number of RNN layers
        layers: ModuleList containing RNNLayer instances
    """
    
    def __init__(self, input_size, hidden_size, num_layers):
        """
        Initialize a multilayer RNN.
        
        Args:
            input_size: Data input feature dimension
            hidden_size: Hidden state size (also the output feature dimension)
            num_layers: Number of layers (must be >= 1)
        """
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # First layer takes input_size, subsequent layers take hidden_size
        layers = [RNNLayer(input_size, hidden_size)]
        for _ in range(num_layers - 1):
            layers.append(RNNLayer(hidden_size, hidden_size))
        
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        """
        Multilayer RNN forward pass.
        
        Args:
            x: Input tensor of shape (B, seq_len, input_size)
        
        Returns:
            last_layer_h: Tensor of shape (B, seq_len, hidden_size) containing
                         outputs produced for each timestep from the last layer
            last_step_h: All hidden states from the last step of shape
                        (num_layers, B, hidden_size)
        """
        h_list = []
        current_input = x
        
        # Process through each layer
        for layer in self.layers:
            all_h, last_h = layer(current_input)
            current_input = all_h  # Output of one layer becomes input to next
            h_list.append(last_h)
        
        last_layer_h = all_h
        last_step_h = th.stack(h_list)
        
        return last_layer_h, last_step_h


class LSTM(nn.Module):
    """
    Multi-layer LSTM implementation.
    
    Stacks multiple LSTMLayer instances to create a deep LSTM network.
    
    Attributes:
        input_size: Input feature dimension
        hidden_size: Hidden state size (also output feature dimension)
        num_layers: Number of LSTM layers
        layers: ModuleList containing LSTMLayer instances
    """
    
    def __init__(self, input_size, hidden_size, num_layers):
        """
        Initialize a multilayer LSTM.
        
        Args:
            input_size: Data input feature dimension
            hidden_size: Hidden state size (also the output feature dimension)
            num_layers: Number of layers (must be >= 1)
        """
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # First layer takes input_size, subsequent layers take hidden_size
        layers = [LSTMLayer(input_size, hidden_size)]
        for _ in range(num_layers - 1):
            layers.append(LSTMLayer(hidden_size, hidden_size))
        
        self.layers = nn.ModuleList(layers)

    def forward(self, x, hc0=None):
        """
        Multilayer LSTM forward pass.
        
        Args:
            x: Input tensor of shape (B, seq_len, input_size)
            hc0: Optional initial hidden and cell states (not used in current implementation)
        
        Returns:
            last_layer_h: Tensor of shape (B, seq_len, hidden_size) containing
                         outputs produced for each timestep from the last layer
            (last_step_h, last_step_c): Tuple of all hidden and cell states from
                                       the last step, each of shape (num_layers, B, hidden_size)
        """
        h_list = []
        c_list = []
        current_input = x
        
        # Process through each layer
        for layer in self.layers:
            all_h, (last_h, last_c) = layer(current_input)
            current_input = all_h  # Output of one layer becomes input to next
            h_list.append(last_h)
            c_list.append(last_c)
        
        last_layer_h = all_h
        last_step_h = th.stack(h_list)
        last_step_c = th.stack(c_list)
        
        return last_layer_h, (last_step_h, last_step_c)

