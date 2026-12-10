import numpy as np

from neural_network import (
    NeuralNetwork,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
    mean_absolute_error,
    mean_absolute_error_derivative,
)


inputs = np.linspace(-1.0, 1.0, 41).reshape(-1, 1)
targets = 2.0 * inputs + 1.0

# Add one unusually large target value.
targets[-1, 0] += 8.0


loss_options = {
    "MSE": (mean_squared_error, mean_squared_error_derivative),
    "MAE": (mean_absolute_error, mean_absolute_error_derivative),
}


for name, (loss_function, loss_derivative) in loss_options.items():
    np.random.seed(42)

    model = NeuralNetwork(
        layer_sizes=[1, 1],
        activation_pairs=[
            (linear, linear_derivative),
        ],
    )

    history = model.fit(
        inputs,
        targets,
        epochs=2000,
        learning_rate=0.01,
        loss_function=loss_function,
        loss_derivative=loss_derivative,
    )

    prediction_at_zero = model.predict(np.array([[0.0]]))

    print(f"{name}:")
    print("  Prediction for x = 0:", prediction_at_zero)
    print("  Final training loss:", history["training_loss"][-1])

# MSE:
# Prediction for x = 0: [[1.19512195]]
# Final training loss: 1.414124245773524
# MAE:
#   Prediction for x = 0: [[1.00487805]]
#   Final training loss: 0.20024390243902368