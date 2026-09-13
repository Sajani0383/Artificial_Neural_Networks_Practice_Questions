import numpy as np

# Input values
x = np.array([-2, -1, 0, 1, 2])

# Step Function
def step(x):
    return np.where(x >= 0, 1, 0)

# Sigmoid Function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Tanh Function
def tanh(x):
    return np.tanh(x)

# ReLU Function
def relu(x):
    return np.maximum(0, x)

print("Input:")
print(x)

print("\nStep Function:")
print(step(x))

print("\nSigmoid Function:")
print(np.round(sigmoid(x), 4))

print("\nTanh Function:")
print(np.round(tanh(x), 4))

print("\nReLU Function:")
print(relu(x))

