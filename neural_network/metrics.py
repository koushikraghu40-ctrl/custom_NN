import numpy as np

# rmse

def rmse(y_true, y_pred):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")
    
    return np.sqrt(np.mean((y_pred - y_true)**2))

# r2 score

def r2_score(y_true, y_pred):
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError("y_true and y_pred must have the same shape")
    
    residual_sum = np.sum((y_true - y_pred)**2)
    total_sum = np.sum((y_true - np.mean(y_true))**2)

    if total_sum == 0:
        return 1.0 if residual_sum == 0 else 0.0

    return 1 - residual_sum/total_sum
