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

inputs = np.linspace(-2.0, 2.0, 101).reshape(-1, 1)
targets = inputs**2 + inputs + 1.0

# Shuffle row indices, then split inputs and targets using the same indices.
indices = np.random.permutation(len(inputs))
split_point = int(0.8 * len(inputs))

training_indices = indices[:split_point]
validation_indices = indices[split_point:]

training_inputs = inputs[training_indices]
training_targets = targets[training_indices]

validation_inputs = inputs[validation_indices]
validation_targets = targets[validation_indices]


model = NeuralNetwork(
    layer_sizes=[1, 12, 1],
    activation_pairs=[
        (tanh, tanh_derivative),
        (linear, linear_derivative),
    ],
)


history = model.fit(
    training_inputs,
    training_targets,
    epochs=3000,
    learning_rate=0.05,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
    batch_size=16,
    validation_data=(validation_inputs, validation_targets),
    patience=30,
    min_delta=0.000001,
)


final_validation_predictions = model.predict(validation_inputs)
final_validation_loss = mean_squared_error(
    validation_targets,
    final_validation_predictions,
)

print("Epochs completed:", len(history["training_loss"]))
print("Final training loss:", history["training_loss"][-1])
print("Validation loss for returned model:", final_validation_loss)

# Epochs completed: 972
# Final training loss: 0.0066314641083792345
# Validation loss for returned model: 0.010530879476710367