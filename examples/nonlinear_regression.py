import numpy as np

from neural_network import (
    NeuralNetwork,
    tanh,
    tanh_derivative,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
)


np.random.seed(42)

# Training data: y = x² + x + 1
inputs = np.linspace(-2.0, 2.0, 81).reshape(-1, 1)
targets = inputs**2 + inputs + 1.0


# The hidden layer learns a nonlinear representation.
# The output layer uses linear activation for regression.
model = NeuralNetwork(
    layer_sizes=[1, 12, 1],
    activation_pairs=[
        (tanh, tanh_derivative),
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


test_inputs = np.array([[-1.5], [0.0], [1.5]])
predictions = model.predict(test_inputs)
expected = test_inputs**2 + test_inputs + 1.0

print("Inputs:")
print(test_inputs)

print("Predictions:")
print(predictions)

print("Expected values:")
print(expected)

print("Final training loss:", history["training_loss"][-1])

# Inputs:
# [[-1.5]
#  [ 0. ]
#  [ 1.5]]
# Predictions:
# [[1.83892074]
#  [0.98170066]
#  [4.78446418]]
# Expected values:
# [[1.75]
#  [1.  ]
#  [4.75]]
# Final training loss: 0.005617490166730044