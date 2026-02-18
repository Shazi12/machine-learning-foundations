"""
Radial Basis Function (RBF) Neural Network

Neural network classifier using Gaussian radial basis functions
to measure similarity between input vectors and training examples.
Includes gradient-based weight updates for model training.

Author: Shanoya Henry
"""

import numpy as np

# Training data: 5 attributes + 1 class label (last column)
data = np.array([
    [0, 1, 0.5, 1, 1, 1],
    [0, 1, 0, 1, 1, 1],
    [0.5, 1, 1, 1, 0.5, 1],
    [0, 0, 0, 0, 1, 1],
    [1, 1, 1, 0, 0, 1],
    [0, 1, 0, 0, 1, 1],
    [0, 1, 0.5, 1, 0, 0],
    [1, 1, 0, 1, 0.5, 0],
    [0.5, 0, 0.5, 0, 1, 0],
    [0, 1, 1, 1, 0, 0],
    [1, 1, 0, 1, 1, 0],
    [0.5, 1, 0, 1, 0.5, 0]
])

# Separate inputs and targets
X_train = data[:, :-1]
y_train = data[:, -1]
y_train_expected = np.array([[1, 0] if y == 0 else [0, 1] for y in y_train])

# Number of hidden neurons, output neurons
num_hidden = 12
num_perceptron = 2

# Initialize weights randomly in range (-0.1, 0.1)
weights = np.random.uniform(-0.1, 0.1, (num_hidden, num_perceptron))

# Hyperparameters
learning_rate = 0.1
epochs = 100
sigma = 1  # Standard deviation for RBF

# Gaussian RBF function
def rbf(x, mu):
    return np.exp(-np.linalg.norm(x - mu) ** 2 / (2 * sigma ** 2))

# Training the RBF Network
for epoch in range(epochs):
    for i in range(len(X_train)):
        # Calculate hidden layer outputs
        hidden_outputs = np.array([rbf(X_train[i], X_train[j]) for j in range(num_hidden)])
    
        # Calculate output layer values
        output = hidden_outputs.dot(weights)
        
        # Apply step function
        y_pred = np.zeros_like(output)  # Initialize the prediction array
        y_pred[np.argmax(output)] = 1    # Set the index of the maximum output to 1

        # Calculate error
        error = y_train_expected[i] - y_pred
        
        # Update weight
        weights += learning_rate * np.outer(hidden_outputs, error)

# Testing the model with given input
test_input = np.array([1, 1, 0, 0, 0])
hidden_outputs_test = np.array([rbf(test_input, X_train[j]) for j in range(num_hidden)])
output_test = hidden_outputs_test.dot(weights)
#y_pred_test = (output_test >= 0.5).astype(int)
y_pred_test = np.zeros_like(output_test)  # Initialize the prediction array
y_pred_test[np.argmax(output_test)] = 1    # Set the index of the maximum output to 1

print("Predicted class:", "pos\nJohnny likes the pie." if y_pred_test[1] > y_pred_test[0] else "neg\nJohnny dislikes the pie.")
