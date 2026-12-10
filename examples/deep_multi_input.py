import numpy as np

from neural_network import (
    NeuralNetwork,
    relu,
    relu_derivative,
    tanh,
    tanh_derivative,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
    rmse,
    r2_score,
)


np.random.seed(42)

inputs = np.random.randn(160, 5)
targets = (
    2.0 * inputs[:, 0]
    - 1.5 * inputs[:, 1]
    + 0.5 * inputs[:, 2] ** 2
    + 0.3 * inputs[:, 3] * inputs[:, 4]
    + 1.0
).reshape(-1, 1)

train_inputs, test_inputs = inputs[:128], inputs[128:]
train_targets, test_targets = targets[:128], targets[128:]

model = NeuralNetwork(
    layer_sizes=[5, 16, 8, 4, 1],
    activation_pairs=[
        (relu, relu_derivative),
        (tanh, tanh_derivative),
        (relu, relu_derivative),
        (linear, linear_derivative),
    ],
)

history = model.fit(
    train_inputs,
    train_targets,
    epochs=1500,
    learning_rate=0.02,
    batch_size=16,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
)

predictions = model.predict(test_inputs)

print("Final training loss:", history["training_loss"][-1])
print("Test RMSE:", rmse(test_targets, predictions))
print("Test R²:", r2_score(test_targets, predictions))
