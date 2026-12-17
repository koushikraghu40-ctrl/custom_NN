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
        activation_gradient = np.asarray(self.activation_derivative(self.z))
        if activation_gradient.ndim == d_output.ndim + 1:
            # Softmax returns a per-sample Jacobian rather than elementwise derivatives.
            d_z = np.einsum("...i,...ij->...j", d_output, activation_gradient)
        else:
            d_z = d_output * activation_gradient

        self.dweights = self.inputs.T @ d_z
        self.dbiases = np.sum(d_z, axis = 0, keepdims = True)
        d_inputs = d_z @ self.weights.T
        return d_inputs


