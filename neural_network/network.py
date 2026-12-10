import numpy as np

from .layer import DenseLayer
from .optimizer import GradientDescent


class NeuralNetwork:

    def __init__(self, layer_sizes, activation_pairs):
        if len(layer_sizes) < 2:
            raise ValueError("A network needs an input layer and an output layer.")

        if any(size <= 0 for size in layer_sizes):
            raise ValueError("Layer sizes must be positive.")

        if len(activation_pairs) != len(layer_sizes) - 1:
            raise ValueError("Provide one activation and derivative for each layer connection.")

        self.layers = []

        for i in range(len(layer_sizes) - 1):
            activation, activation_derivative = activation_pairs[i]

            layer = DenseLayer(
                input_size=layer_sizes[i],
                output_size=layer_sizes[i + 1],
                activation=activation,
                activation_derivative=activation_derivative,
            )

            self.layers.append(layer)

    def predict(self, inputs):
        output = inputs

        for layer in self.layers:
            output = layer.forward(output)

        return output

    def fit(
        self,
        inputs,
        targets,
        epochs,
        learning_rate,
        loss_function,
        loss_derivative,
        batch_size=None,
        validation_data=None,
        patience=None,
        min_delta=0.0,
    ):
        sample_count = len(inputs)

        if sample_count != len(targets):
            raise ValueError("inputs and targets must have the same number of samples.")

        if sample_count == 0:
            raise ValueError("Training data cannot be empty.")

        if batch_size is None:
            batch_size = sample_count

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if patience is not None and validation_data is None:
            raise ValueError("Early stopping requires validation_data.")

        history = {
            "training_loss": [],
            "validation_loss": [],
        }

        optimizer = GradientDescent(learning_rate)

        best_validation_loss = float("inf")
        epochs_without_improvement = 0
        best_parameters = None

        if validation_data is not None:
            validation_inputs, validation_targets = validation_data

        for _ in range(epochs):
            shuffled_indices = np.random.permutation(sample_count)
            total_epoch_loss = 0.0

            for start in range(0, sample_count, batch_size):
                batch_indices = shuffled_indices[start:start + batch_size]

                input_batch = inputs[batch_indices]
                target_batch = targets[batch_indices]

                predictions = self.predict(input_batch)

                batch_loss = loss_function(target_batch, predictions)
                d_output = loss_derivative(target_batch, predictions)

                for layer in reversed(self.layers):
                    d_output = layer.backward(d_output)

                for layer in self.layers:
                    optimizer.update(layer)

                total_epoch_loss += batch_loss * len(batch_indices)

            average_training_loss = total_epoch_loss / sample_count
            history["training_loss"].append(average_training_loss)

            if validation_data is not None:
                validation_predictions = self.predict(validation_inputs)
                validation_loss = loss_function(
                    validation_targets,
                    validation_predictions,
                )
                history["validation_loss"].append(validation_loss)

                if validation_loss < best_validation_loss - min_delta:
                    best_validation_loss = validation_loss
                    epochs_without_improvement = 0

                    best_parameters = [
                        (layer.weights.copy(), layer.biases.copy())
                        for layer in self.layers
                    ]
                else:
                    epochs_without_improvement += 1

                if patience is not None and epochs_without_improvement >= patience:
                    for layer, (best_weights, best_biases) in zip(
                        self.layers,
                        best_parameters,
                    ):
                        layer.weights = best_weights
                        layer.biases = best_biases

                    break

        return history