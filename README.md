\\ NEURAL NETWORK \\

Most people learn neural networks by calling .fit() on a black box. They tune numbers they do not understand ans call it engineering.

This library goes the other way. Python, Numpy, and seven small files. Nothing hides behind autograd. you can read the whole thing in one sitting, trace every matrix multiply by hand, and change the shape of a network without touching the libraray.


\\ WHAT MATTERS \\

A network is not a fixed diagram. it is a list of widths and a list of rulers for bending numbers.

Give Neural Network [1,1] and you wwill get a line. Give it [5,16,8,4,1] with different activations on every jump and you get a deep regressor. The library does not care. It builds one \ DenseLayer \ per connection and stays out of your way.


\\ THE PARTS \\

Every file has one job . When a file starts doing two jobs, split it.

" layer.py "

holds DenseLayer. A layer owns weights, baises, one actvation, and its derivative. It remembers what came in so it can explain what went wrong on the way back.

" network.py "

holds \ NeuralNetwork \ . It wires layers together, runs data forward, runs error backward, shuffles rows, and stops early when validation stops getting better.

" optimizer.py "

holds \ GradientDescent \ . One job : move weights and biases opposite their gradients by 'learning_rate' .

" activations.py "

holds relu, sigmoid, tanh, linear, leaky_relu, elu and gelu, each paired with its derivative.

" losses.py "

holds mean_squared_error and mean_absoulte_error, each paired with its derivative.

" metrics.py "

holds rmse and r2_scorce. Metrics judge a model. Losses steer it. Do not mix them up.

" init_.py "

decides what a stranger sees when they import package.


\\ HOW ONE STEP ACTUALLY WORKS \\

Suppose inputs has shape (batch_size, input_size).
Textbooks write a single column vector as z = W a + b. Here, each row is one sample, so the code writes:

z = inputs @ weights + biases
output = activation(z)

weights has shape (input_size, output_size). biases has shape (1, output_size) and stretches across every row in the batch.

That is the easy half. Backpropagation is where people wave their hands. Do not wave your hands.

The loss hands the last layer d_output, which asks: if this layer's output nudges up, how fast does the loss move? First, cross the activation in reverse:

d_z = d_output * activation_derivative(z)

dweights = inputs.T @ d_z
dbiases = np.sum(d_z, axis=0, keepdims=True)
d_inputs = d_z @ weights.T

Then GradientDescent.update(layer) subtracts learning_rate * dweights and learning_rate * dbiases. No magic. Just the chain rule, written where you can see it.


\\ SETUP \\

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt


\\ BUILD A NETWORK \\

import numpy as np
from neural_network import (
    NeuralNetwork,
    relu,
    relu_derivative,
    tanh,
    tanh_derivative,
    linear,
    linear_derivative,
    mean_squared_error,
    mean_squared_error_derivative,
)

rng = np.random.default_rng(42)
inputs = rng.normal(size=(120, 5))
targets = (
    2.0 * inputs[:, 0]
    - 1.5 * inputs[:, 1]
    + 0.5 * inputs[:, 2] ** 2
    + 0.3 * inputs[:, 3] * inputs[:, 4]
).reshape(-1, 1)

model = NeuralNetwork(
    layer_sizes=[5, 16, 8, 4, 1],
    activation_pairs=[
        (relu, relu_derivative),
        (tanh, tanh_derivative),
        (relu, relu_derivative),
        (linear, linear_derivative),
    ],
)

history = model.fit(
    inputs,
    targets,
    epochs=1500,
    learning_rate=0.01,
    batch_size=16,
    loss_function=mean_squared_error,
    loss_derivative=mean_squared_error_derivative,
)

print(model.predict(inputs[:3]))

Run examples from the repository root:

python examples/your_script.py


\\ CHOICES AND SHARP EDGES \\

• Starting weights are np.random.randn(input_size, output_size) * np.sqrt(1.0 / input_size). Simple to read. In deeper networks, small weights shrink signals fast.

• Passing (fn, fn_derivative) pairs keeps the code honest—you see both halves. The price is discipline. If you change alpha on leaky_relu or elu, change it on the derivative too with functools.partial.

• MSE squares big mistakes, so one wild point drags a line toward it. MAE pushes with constant size (sign(y_pred - y_true) / size), so outliers bully it less.

• Smaller batches do not make each gradient smarter. They make more updates per epoch. Compare step counts, not just epoch counts.

• Early stopping watches validation loss, not training loss. Training loss flatters you. Validation loss tells you what happens on data the network did not memorize.