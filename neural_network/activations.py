import numpy as np
from math import erf, sqrt, pi

# relu
def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)
# return z does not work as z can be array 

# sigmoid
def sigmoid(z):
    return 1/(1 + np.exp(-z))

def sigmoid_derivative(z):
    a = sigmoid(z)
    return a*(1 - a)

# tanh
def tanh(z):
    return np.tanh(z)
    # return 1 - (2/(1 + np.exp(2*z))) for very large negative z, 1 - (2/(1 + np.exp(2*z))) 
    # can cause numerical issues. np.tanh(z) handles extreme values more safely.

def tanh_derivative(z):
    a = tanh(z)
    return 1 - a**2

# linear
def linear(z):
    return z

def linear_derivative(z):
    return np.ones_like(z, dtype = float)

# leaky relu 
# keeps positive values and scales negative values by alpha
def leaky_relu(z, alpha = 0.01):
    return np.where(z > 0 , z, alpha*z)

def leaky_relu_derivative(z, alpha = 0.01):
    return np.where(z > 0 , 1.0 , alpha)

# Exponential Linear Unit

def elu (z, alpha = 1.0):
    return np.where(z > 0, z, alpha*np.expm1(z)) 
    # expm1(z) = exp(z) - 1

def elu_derivative(z, alpha = 1.0):
    return np.where(z > 0 , 1.0 , alpha*np.exp(z))

# gaussian error linear unit

def gelu(z):
    cdf = 0.5 * (1.0 + np.vectorize(erf)(z/sqrt(2.0)))
    return z * cdf
    # np.vectorize(erf)(...) applies erf to every value in z

def gelu_derivative(z):
    cdf = 0.5 * (1.0 + np.vectorize(erf)(z/sqrt(2.0)))
    pdf = np.exp(-0.5 * z**2)/(sqrt(2.0 * pi))
    return cdf + z*pdf

# softmax
def softmax(z):
    z = np.asarray(z)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)

def softmax_derivative(z):
    probabilities = softmax(z)
    diagonal = probabilities[..., :, None] * np.eye(probabilities.shape[-1])
    return diagonal - probabilities[..., :, None] * probabilities[..., None, :]

