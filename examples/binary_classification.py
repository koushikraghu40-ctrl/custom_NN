import numpy as np

from neural_network import *


np.random.seed(42)

inputs = np.array(
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
)
targets = np.array([[0.0], [1.0], [1.0], [0.0]])

model = NeuralNetwork(
    layer_sizes=[2, 8, 1],
    activation_pairs=[
        (tanh, tanh_derivative),
        (sigmoid, sigmoid_derivative),
    ],
)
history = model.fit(
    inputs,
    targets,
    epochs=10000,
    learning_rate=0.1,
    loss_function=binary_cross_entropy,
    loss_derivative=binary_cross_entropy_derivative,
    batch_size=4,
)

print(f"Training loss: {history['training_loss'][-1]:.6f}")
for point, probability in zip(inputs, model.predict(inputs)):
    predicted_class = int(probability[0] >= 0.5)
    print(
        f"Input {point.astype(int).tolist()} -> "
        f"probability {probability[0]:.4f}, class {predicted_class}"
    )

# Training loss: 0.001987
# Input [0, 0] -> probability 0.0005, class 0
# Input [0, 1] -> probability 0.9981, class 1
# Input [1, 0] -> probability 0.9974, class 1
# Input [1, 1] -> probability 0.0029, class 0