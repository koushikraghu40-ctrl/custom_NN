import numpy as np

from neural_network import (
    NeuralNetwork,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
)
from neural_network.metrics import rmse, r2_score


training_inputs = np.array([
    [0.0],
    [1.0],
    [2.0],
    [3.0],
])

training_targets = np.array([
    [1.0],
    [3.0],
    [5.0],
    [7.0],
])


model = NeuralNetwork(
    layer_sizes=[1, 1],
    activation_pairs=[
        (linear, linear_derivative),
    ],
)

model.fit(
    training_inputs,
    training_targets,
    epochs=1000,
    learning_rate=0.01,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
)


test_inputs = np.array([
    [4.0],
    [5.0],
    [6.0],
])

test_targets = np.array([
    [9.0],
    [11.0],
    [13.0],
])

predictions = model.predict(test_inputs)

print("Predictions:")
print(predictions)
print("RMSE:", rmse(test_targets, predictions))
print("R²:", r2_score(test_targets, predictions))

# [[ 9.00010869]
#  [11.00016697]
#  [13.00022525]]
# RMSE: 0.00017362121385576366
# R²: 0.9999999886958778