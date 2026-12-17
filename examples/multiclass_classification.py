import numpy as np

from neural_network import *


np.random.seed(42)

inputs = np.array(
    [
        [-2.0, -2.0],
        [-1.5, -2.5],
        [0.0, 2.5],
        [0.5, 2.0],
        [2.5, -1.5],
        [2.0, -2.0],
    ]
)
class_labels = np.array([0, 0, 1, 1, 2, 2])
targets = np.eye(3)[class_labels]

model = NeuralNetwork(
    layer_sizes=[2, 8, 3],
    activation_pairs=[
        (relu, relu_derivative),
        (softmax, softmax_derivative),
    ],
)
history = model.fit(
    inputs,
    targets,
    epochs=3000,
    learning_rate=0.05,
    loss_function=categorical_cross_entropy,
    loss_derivative=categorical_cross_entropy_derivative,
    batch_size=6,
)

test_points = np.array(
    [[-1.8, -1.8], [0.2, 2.2], [2.2, -1.8]]
)
probabilities = model.predict(test_points)

print(f"Training loss: {history['training_loss'][-1]:.6f}")
for point, class_probabilities in zip(test_points, probabilities):
    predicted_class = int(np.argmax(class_probabilities))
    print(
        f"Point {point.tolist()} -> probabilities "
        f"{np.round(class_probabilities, 3).tolist()}, "
        f"class {predicted_class}"
    )

# Training loss: 0.000386
# Point [-1.8, -1.8] -> probabilities [0.999, 0.001, 0.0], class 0
# Point [0.2, 2.2] -> probabilities [0.0, 1.0, 0.0], class 1
# Point [2.2, -1.8] -> probabilities [0.0, 0.0, 1.0], class 2
