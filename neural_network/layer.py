import numpy as np

class DenseLayer:

    def __init__(self, input_size, output_size, activation , activation_derivative):

        self.weights = np.random.randn(input_size, output_size) * np.sqrt(1.0 / input_size)
        # Scale starting weights by np.sqrt(1.0 / input_size)

        self.biases = np.zeros((1, output_size))
        self.activation = activation
        self.activation_derivative = activation_derivative

        self.inputs = None
        self.z = None
        self.output = None

    def forward(self, inputs):
        self.inputs = inputs
        self.z = inputs @ self.weights + self.biases
        self.output = self.activation(self.z)
        return self.output

    # d_output is the gradient of the loss with respect to this layer’s activated outputs
    def backward(self, d_output):
        d_z = d_output * self.activation_derivative(self.z)

        self.dweights = self.inputs.T @ d_z
        self.dbiases = np.sum(d_z, axis = 0, keepdims = True)
        d_inputs = d_z @ self.weights.T
        return d_inputs


# Final training loss: 0.003127772253464341
# Test RMSE: 0.5992168182091526
# Test R²: 0.9127271810748756