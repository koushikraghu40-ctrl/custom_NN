# Neural Network From Scratch

This project is a small neural network library written from scratch in Python using NumPy. It does not use PyTorch or TensorFlow. Its object-oriented design lets you choose the size and activation of each layer without changing the library source code.

## How the Network Works

The network sends input data forward to make predictions. It then measures the error and sends gradients backward to update the weights and biases.

```mermaid
flowchart LR
    X[Input data] --> D[DenseLayer<br/>weights and biases]
    D --> A[Activation function]
    A --> P[Predictions]
    P --> L[Loss function]
    L --> LD[Loss derivative]
    LD --> B[Backward pass<br/>calculate gradients]
    B --> G[GradientDescent update]
    G -. updates weights and biases .-> D
```

## Project Structure

```text
custom_NN/
├── neural_network/
│   ├── __init__.py          # Public classes and functions
│   ├── activations.py       # Activation functions and derivatives, including softmax
│   ├── layer.py             # Dense layer forward and backward calculations
│   ├── losses.py            # Regression and classification losses
│   ├── metrics.py           # RMSE and R² evaluation metrics
│   ├── network.py           # Network creation, training, and prediction
│   └── optimizer.py         # Gradient descent weight updates
├── examples/
│   ├── activation_comparison.py      # Compare activation functions
│   ├── full_complete_example.py      # Train and evaluate a deep housing model
│   ├── loss_comparison.py            # Compare MSE and MAE with an outlier
│   ├── mini_batch_training.py        # Compare different batch sizes
│   ├── multi_output_regression.py   # Predict more than one target
│   ├── sample_housing.csv            # Example housing data
│   └── validation_early_stopping.py # Train with validation and early stopping
├── .gitignore               # Files Git should ignore
├── pyproject.toml           # Package build and install settings
├── requirements.txt         # NumPy and pandas for the examples
└── README.md                # Project guide
```

## Installation

From the project root, install the library with:

```bash
pip install .
```

For development, use an editable install instead:

```bash
pip install -e .
```

The core library needs NumPy. To install the extra dependency used by the CSV example, install the example requirements:

```bash
pip install -r requirements.txt
```

## Quickstart

This example builds a one-layer network, trains it to learn a straight line, and predicts a new value:

```python
import numpy as np
from neural_network import *

inputs = np.array([[0.0], [1.0], [2.0], [3.0]])
targets = np.array([[1.0], [3.0], [5.0], [7.0]])

model = NeuralNetwork(
    layer_sizes=[1, 1],
    activation_pairs=[(linear, linear_derivative)],
)

history = model.fit(
    inputs,
    targets,
    epochs=1000,
    learning_rate=0.01,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
)

print(model.predict(np.array([[4.0]])))
```

`layer_sizes` gives the number of values in each layer. Provide one activation and its derivative for every connection between layers. The network creates the required `DenseLayer` objects automatically.

Run an example from the project root with:

```bash
python examples/full_complete_example.py
```

## Core Classes

| Class | What it does |
|---|---|
| `NeuralNetwork` | Builds the layers, trains on data, and makes predictions. |
| `DenseLayer` | Applies weights, biases, and an activation function to a layer of data. |
| `GradientDescent` | Updates weights and biases using their gradients and a learning rate. |

## Activation Functions

| Function | What it does | Common use |
|---|---|---|
| `relu` | Returns zero for negative values and keeps positive values. | A simple default for hidden layers. |
| `leaky_relu` | Keeps positive values and gives negative values a small slope. | Hidden layers when you want a gradient for negative inputs. |
| `elu` | Keeps positive values and smoothly curves negative values toward a limit. | Hidden layers that benefit from smooth negative outputs. |
| `gelu` | Smoothly gates values instead of making a sharp cutoff. | Smooth hidden-layer activation. |
| `sigmoid` | Maps values between 0 and 1. | Probability-like outputs or gates. |
| `tanh` | Maps values between -1 and 1. | Hidden layers when centered outputs are useful. |
| `linear` | Leaves values unchanged. | Regression output layers. |
| `softmax` | Converts scores into class probabilities that sum to 1 for each row. | Output layer for multi-class classification; pair with categorical cross-entropy. |

Each activation has a matching derivative function for the backward pass. Softmax uses its full Jacobian during backpropagation. For `leaky_relu` and `elu`, use the same `alpha` value for the activation and its derivative if you change the default.

## Loss Functions and Metrics

| Function | Type | When to use it |
|---|---|---|
| `mean_squared_error` | Loss | Training when large errors should count much more than small errors. |
| `mean_absolute_error` | Loss | Training when you want an error measure that is less affected by outliers. |
| `binary_cross_entropy` | Loss | Binary labels with a `sigmoid` output. |
| `categorical_cross_entropy` | Loss | One-hot class labels with a `softmax` output. |
| `rmse` | Metric | Reporting prediction error in the same units as the target. Lower is better. |
| `r2_score` | Metric | Summarizing how well predictions explain variation in the target. A value closer to 1 is better; it can be negative. |

Losses guide training. Metrics help evaluate a model. The categorical loss derivative is with respect to the softmax probabilities; the softmax Jacobian converts it to the gradient needed by the preceding layer.

## Examples

Run scripts from the project root with `python examples/<script>.py`.

| Script | What it demonstrates |
|---|---|
| `binary_classification.py` | Learns the XOR pattern with a sigmoid output and binary cross-entropy. |
| `multiclass_classification.py` | Learns three coordinate clusters with one-hot labels and softmax. |
| `full_complete_example.py` | Loads housing data with pandas, scales it, trains a deep network with validation and early stopping, and reports regression metrics. |
| `activation_comparison.py` | Trains the same small model with the available activation functions. |
| `loss_comparison.py` | Compares MSE and MAE when the training data contains an outlier. |
| `mini_batch_training.py` | Compares training with batch sizes 1, 8, and full batch. |
| `multi_output_regression.py` | Learns to predict two targets from one input. |
| `validation_early_stopping.py` | Uses validation loss to stop training and restore the best model weights. |

### Example Results

These are results from the example scripts with their current settings. Training results can vary if the data, random seed, or settings change.

| Experiment | Observed result | Takeaway |
|---|---|---|
| Activation comparison | On the curved target, Tanh reached MSE `0.001752`, Leaky ReLU `0.002645`, and Linear `1.493539`. | Non-linear activations fit this curved pattern much better than a linear hidden layer. |
| Outlier comparison | At `x = 0`, the target without the outlier is 1. MSE predicted about `1.195`; MAE predicted about `1.005`. | The MAE-trained line stayed closer to the ordinary data in this outlier example. |
| Batch-size comparison | After 100 epochs, final MSE was about `1.03e-16` for batch 1, `0.000794` for batch 8, and `0.02199` for full batch. | Batch 1 makes 40 updates per epoch, batch 8 makes 5, and full batch makes 1. The script compares learning progress, not wall-clock speed. |

The MSE and MAE loss values use different definitions, so their raw values should not be compared directly.

## Requirements and Scope

The `neural_network` package uses Python and NumPy only. It has no PyTorch or TensorFlow dependency. Pandas is used only by the housing example to read its CSV file; it is not imported by the core library.
