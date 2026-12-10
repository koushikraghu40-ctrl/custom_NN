import numpy as np

from neural_network import (
    NeuralNetwork,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
)


np.random.seed(42)

inputs = np.array([
    [0.0],
    [1.0],
    [2.0],
    [3.0],
])

# Column 1 is y1; column 2 is y2
targets = np.array([
    [1.0,  3.0],
    [3.0,  2.0],
    [5.0,  1.0],
    [7.0,  0.0],
])


model = NeuralNetwork(
    layer_sizes=[1, 2],
    activation_pairs=[
        (linear, linear_derivative),
    ],
)


history = model.fit(
    inputs,
    targets,
    epochs=2000,
    learning_rate=0.01,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
)


new_inputs = np.array([[4.0]])
predictions = model.predict(new_inputs)

print("Input:", new_inputs)
print("Predicted outputs [y1, y2]:")
print(predictions)
print("Expected outputs:", np.array([[9.0, -1.0]]))
print("Final training loss:", history["training_loss"][-1])

# Input: [[4.]]
# Predicted outputs [y1, y2]:
# [[ 9.00012148 -0.99357592]]
# Expected outputs: [[ 9. -1.]]
# Final training loss: 9.870552117881516e-06