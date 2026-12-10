import numpy as np
from functools import partial

from neural_network import (
    NeuralNetwork,
    leaky_relu,
    leaky_relu_derivative,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
)


inputs = np.linspace(-2.0, 2.0, 81).reshape(-1, 1)
targets = inputs**2 + inputs + 1.0

alpha = 0.2

leaky_activation = partial(leaky_relu, alpha=alpha)
leaky_activation_derivative = partial(leaky_relu_derivative, alpha=alpha)

model = NeuralNetwork(
    layer_sizes=[1, 12, 1],
    activation_pairs=[
        (leaky_activation, leaky_activation_derivative),
        (linear, linear_derivative),
    ],
)

history = model.fit(
    inputs,
    targets,
    epochs=5000,
    learning_rate=0.05,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
)

test_inputs = np.array([[-1.0], [0.0], [1.0]])
predictions = model.predict(test_inputs)

print("Leaky ReLU alpha:", alpha)
print("Inputs:")
print(test_inputs)
print("Predictions:")
print(predictions)
print("Final training loss:", history["training_loss"][-1])

# Leaky ReLU alpha: 0.2
# Inputs:
# [[-1.]
#  [ 0.]
#  [ 1.]]
# Predictions:
# [[0.87526731]
#  [1.00370371]
#  [3.18304593]]
# Final training loss: 0.0254274707099073