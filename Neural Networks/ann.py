"""
Artificial Neural Network (ANN)

Feedforward neural network implemented with forward propagation
and backpropagation. Includes configurable hidden layers and
training over multiple epochs to analyze learning dynamics.

Author: Shanoya Henry
"""

import numpy as np

# sigFun function
def sigFun(x):
    return 1 / (1 + np.exp(-x))


def sigFun_derivative(x):
    return x * (1 - x)

# Initialize network parameters
def initialize_weights(input_size, hidden_size, output_size):
    W1 = np.random.uniform(-0.1, 0.1, (input_size, hidden_size))  # Input to hidden weights
    W2 = np.random.uniform(-0.1, 0.1, (hidden_size, output_size))  # Hidden to output weights
    return W1, W2

# Forward pass
def forward_pass(X, W1, W2):
    hidden_input = np.dot(X, W1)
    hidden_output = sigFun(hidden_input)
    
    final_input = np.dot(hidden_output, W2)
    final_output = sigFun(final_input)
    
    return hidden_output, final_output

# Backpropagation and weight update
def backpropagation(X, y, hidden_output, final_output, W1, W2, learning_rate):
    # Output layer error
    output_error = y - final_output
    output_delta = output_error * sigFun_derivative(final_output)
    
    # Hidden layer error
    hidden_error = output_delta.dot(W2.T)
    hidden_delta = hidden_error * sigFun_derivative(hidden_output)
    
    # Update weights
    W2 += learning_rate * hidden_output.T.dot(output_delta)
    W1 += learning_rate * X.T.dot(hidden_delta)
    
    return W1, W2

# Train the neural network
def train_neural_network(X, y, hidden_neurons, epochs, learning_rate):
    input_neurons = X.shape[1]
    output_neurons = 1
    W1, W2 = initialize_weights(input_neurons, hidden_neurons, output_neurons)
    
    for epoch in range(epochs):
        # Forward pass
        hidden_output, final_output = forward_pass(X, W1, W2)
        
        # Backpropagation
        W1, W2 = backpropagation(X, y, hidden_output, final_output, W1, W2, learning_rate)
        
    # Calculate MSE
    mse = np.mean((y - final_output) ** 2)
    return mse

# Main execution
X = np.array([[0, 0, 0], 
              [0, 0, 1], 
              [0, 1, 0], 
              [0, 1, 1], 
              [1, 0, 0], 
              [1, 0, 1], 
              [1, 1, 0], 
              [1, 1, 1]])

y = np.array([[0], [1], [1], [0], [1], [0], [0], [1]])

# Training settings
epochs = 6000
learning_rate = 0.3

# Train with 1 hidden neuron
mse_1 = train_neural_network(X, y, hidden_neurons=1, epochs=epochs, learning_rate=learning_rate)
print(f"MSE with 1 hidden neuron: {mse_1}")

# Train with 2 hidden neurons
mse_2 = train_neural_network(X, y, hidden_neurons=2, epochs=epochs, learning_rate=learning_rate)
print(f"MSE with 2 hidden neurons: {mse_2}")

# Train with 3 hidden neurons
mse_3 = train_neural_network(X, y, hidden_neurons=3, epochs=epochs, learning_rate=learning_rate)
print(f"MSE with 3 hidden neurons: {mse_3}")

