import numpy as np

# Input
X = np.array([1, 2])

# Weights between input and hidden layer
W1 = np.array([
    [0.5, 0.4],
    [0.3, 0.2]
])

# Bias of hidden layer
b1 = np.array([0.1, 0.1])

# Weights between hidden and output layer
W2 = np.array([0.6, 0.7])

# Bias of output layer
b2 = 0.1

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Forward propagation
hidden_input = np.dot(X, W1) + b1
hidden_output = sigmoid(hidden_input)

output_input = np.dot(hidden_output, W2) + b2
output = sigmoid(output_input)

print("Input:")
print(X)

print("\nHidden Layer Input:")
print(np.round(hidden_input, 4))

print("\nHidden Layer Output:")
print(np.round(hidden_output, 4))

print("\nOutput Layer Input:")
print(np.round(output_input, 4))

print("\nFinal Output:")
print(np.round(output, 4))

