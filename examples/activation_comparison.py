import numpy as np
from functools import partial

from neural_network import NeuralNetwork, mean_squared_error, mean_squared_error_derivative
from neural_network.activations import (
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
    linear,
    linear_derivative,
    leaky_relu,
    leaky_relu_derivative,
    elu,
    elu_derivative,
    gelu,
    gelu_derivative,
)


inputs = np.linspace(-2.0, 2.0, 81).reshape(-1, 1)
targets = inputs**2 + inputs + 1.0

activations = {
    "ReLU": (relu, relu_derivative),
    "Sigmoid": (sigmoid, sigmoid_derivative),
    "Tanh": (tanh, tanh_derivative),
    "Leaky ReLU": (leaky_relu, leaky_relu_derivative),
    "ELU": (
        partial(elu, alpha=1.0),
        partial(elu_derivative, alpha=1.0),
    ),
    "GELU": (gelu, gelu_derivative),
    "Linear": (linear, linear_derivative),
}


for name, (activation, activation_derivative) in activations.items():
    np.random.seed(42)

    model = NeuralNetwork(
        layer_sizes=[1, 12, 1],
        activation_pairs=[
            (activation, activation_derivative),
            (linear, linear_derivative),
        ],
    )

    history = model.fit(
        inputs,
        targets,
        epochs=4000,
        learning_rate=0.03,
        loss_function=mean_squared_error,
        loss_derivative=mean_squared_error_derivative,
    )

    final_loss = history["training_loss"][-1]
    print(f"{name}: final training loss = {final_loss:.6f}")

# ReLU: final training loss = 0.005048
# Sigmoid: final training loss = 0.078116
# Tanh: final training loss = 0.015113
# Leaky ReLU: final training loss = 0.003525
# ELU: final training loss = 0.055269
# GELU: final training loss = 0.018054
# Linear: final training loss = 1.493539