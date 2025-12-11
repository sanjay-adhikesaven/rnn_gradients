# RNN and Gradient Analysis

This package provides educational implementations of RNN and LSTM layers, along with utilities for analyzing gradient flow through recurrent networks. The code demonstrates key concepts in deep learning including vanishing/exploding gradients and how different architectures handle sequential data.

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Install the package (optional, for development):
```bash
pip install -e .
```

## Package Structure

```
src/rnn_gradients/
├── __init__.py          # Package initialization and exports
├── models.py            # RNN, LSTM, and regression model implementations
├── utils.py             # Data generation, loss functions, and utilities
├── visualization.py     # Interactive gradient visualization tools
└── training.py          # Training functions for recurrent models
```

## Usage

### Basic RNN Usage

```python
from rnn_gradients import RNNLayer, RecurrentRegressionModel

# Create a single-layer RNN
rnn = RNNLayer(input_size=1, hidden_size=16)
model = RecurrentRegressionModel(rnn, output_dim=1)

# Forward pass
import torch as th
x = th.randn(2, 10, 1)  # (batch, seq_len, input_size)
predictions, hidden_states = model(x)
```

### Multi-layer Models

```python
from rnn_gradients import RNN, LSTM, RecurrentRegressionModel

# Create multi-layer models
rnn = RNN(input_size=1, hidden_size=32, num_layers=2)
lstm = LSTM(input_size=1, hidden_size=32, num_layers=2)

model_rnn = RecurrentRegressionModel(rnn)
model_lstm = RecurrentRegressionModel(lstm)
```

### Training

```python
from rnn_gradients import train_all

# Train multiple architectures
models, losses = train_all(
    hidden_size=32,
    lr=1e-4,
    num_batches=5000,
    last_timestep_only=False
)
```

### Gradient Visualization

```python
from rnn_gradients import RNNLayer, GradientVisualizer

# Create visualizer
rnn = RNNLayer(input_size=1, hidden_size=16)
gv = GradientVisualizer(rnn, last_timestep_only=True)

# Create interactive visualization
gv.create_visualization()
```

## Key Features

- **RNN and LSTM Implementations**: Single and multi-layer variants
- **Gradient Analysis**: Tools for visualizing gradient flow and understanding vanishing/exploding gradients
- **Training Utilities**: Functions for training and comparing different architectures
- **Educational Focus**: Clean, well-documented code designed for learning

## Testing

The original notebook contains test cases that validate the implementations. You can run similar tests by importing the modules and using the same test patterns.

## Notes

- This package is designed for educational purposes
- The implementations follow PyTorch conventions and can be used with standard PyTorch optimizers
- For production use, consider using PyTorch's built-in `nn.RNN` and `nn.LSTM` modules

