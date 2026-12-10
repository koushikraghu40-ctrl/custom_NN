import numpy as np

from neural_network import (
    NeuralNetwork,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
)


# Training data: y = 2x + 1
inputs = np.array([
    [0.0],
    [1.0],
    [2.0],
    [3.0],
])

targets = np.array([
    [1.0],
    [3.0],
    [5.0],
    [7.0],
])


# One input, one output, with a linear activation
model = NeuralNetwork(
    layer_sizes=[1, 1],
    activation_pairs=[
        (linear, linear_derivative),
    ],
)


history = model.fit(
    inputs,
    targets,
    epochs=1000,
    learning_rate=0.01,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
)


new_inputs = np.array([[4.0]])
predictions = model.predict(new_inputs)

print("Prediction for x = 4:", predictions)
print("Final training loss:", history["training_loss"][-1])

# Prediction for x = 4: [[9.00010817]]
# Final training loss: 5.628141638094669e-09