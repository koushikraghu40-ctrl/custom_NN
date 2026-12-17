import numpy as np

# mse

def mean_squared_error(y_true, y_pred):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")

    return np.mean((y_pred - y_true)**2)

def mean_squared_error_derivative(y_true, y_pred):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")

    return 2*(y_pred - y_true)/y_true.size
    # y_true.size is the number of values being averaged over, so dividing by it accounts for the mean.
    # The result is an array of gradients, one for each prediction.


# mae

def mean_absolute_error(y_true , y_pred):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")
    return np.mean(abs(y_true - y_pred))

def mean_absolute_error_derivative(y_true , y_pred):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")
    return np.sign(y_pred - y_true)/y_true.size
    # np.sign returns −1 for a negative error, 1 for a positive error, and 0 for an exact match


# binary cross entropy
def binary_cross_entropy(y_true, y_pred, eps=1e-15):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(
        y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
    )


def binary_cross_entropy_derivative(y_true, y_pred, eps=1e-15):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return ((y_pred - y_true) / (y_pred * (1 - y_pred))) / y_true.size


# categorical cross entropy; use with one-hot targets and softmax output
def categorical_cross_entropy(y_true, y_pred, eps=1e-15):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.sum(y_true * np.log(y_pred)) / len(y_true)


def categorical_cross_entropy_derivative(y_true, y_pred, eps=1e-15):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -y_true / (y_pred * len(y_true))

