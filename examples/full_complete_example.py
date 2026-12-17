from pathlib import Path
import numpy as np
import pandas as pd

from neural_network import *

np.random.seed(42)

# 1. Load CSV and split 80/20
df = pd.read_csv(Path(__file__).with_name("sample_housing.csv"))
X = df[["area", "bedrooms", "age"]].to_numpy(dtype=float)
y = df[["price"]].to_numpy(dtype=float)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 2. Scale data
X_mean, X_std = X_train.mean(axis=0), X_train.std(axis=0)
y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)

X_train = (X_train - X_mean) / X_std
X_test = (X_test - X_mean) / X_std
y_train = (y_train - y_mean) / y_std
y_test_scaled = (y_test - y_mean) / y_std

# 3. Build and train deep network (3 hidden layers + output layer)
model = NeuralNetwork(
    layer_sizes=[3, 16, 8, 4, 1],
    activation_pairs=[
        (relu, relu_derivative),
        (tanh, tanh_derivative),
        (leaky_relu, leaky_relu_derivative),
        (linear, linear_derivative),
    ],
)

history = model.fit(
    X_train,
    y_train,
    epochs=1500,
    learning_rate=0.01,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
    batch_size=8,
    validation_data=(X_test, y_test_scaled),
    patience=40,
)

# 4. Predict and print results
predictions = model.predict(X_test) * y_std + y_mean
print(f"Epochs run: {len(history['training_loss'])}")
print(f"Test RMSE:  ${rmse(y_test, predictions):,.2f}")
print(f"Test R²:    {r2_score(y_test, predictions):.4f}")


# Epochs run: 92
# Test RMSE:  $12,967.63
# Test R�:    0.9406