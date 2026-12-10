import numpy as np

from neural_network import (
    NeuralNetwork,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
)


inputs = np.linspace(0.0, 1.0, 40).reshape(-1, 1)
targets = 2.0 * inputs + 1.0

batch_sizes = [1, 8, None]

for batch_size in batch_sizes:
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
        epochs=100,
        learning_rate=0.03,
        loss_function=mean_squared_error,
        loss_derivative=mean_squared_error_derivative,
        batch_size=batch_size,
    )

    label = "full batch" if batch_size is None else f"batch size {batch_size}"

    print(f"{label}:")
    print("  Final training loss:", history["training_loss"][-1])
    print("  Prediction for x = 0.5:", model.predict(np.array([[0.5]])))

# batch size 1:
#   Final training loss: 2.45107135466554e-16
#   Prediction for x = 0.5: [[2.]]
# batch size 8:
#   Final training loss: 0.0018107145301542713
#   Prediction for x = 0.5: [[2.00548027]]
# full batch:
#   Final training loss: 0.05007140009019846
#   Prediction for x = 0.5: [[2.02696499]]