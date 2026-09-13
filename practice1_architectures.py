import numpy as np

# -------------------------------
# 1. Single Layer Network
# -------------------------------

inputs = np.array([1, 2])
weights = np.array([0.5, 0.5])
bias = 0.5

output = np.dot(inputs, weights) + bias

print("1. Single Layer Network")
print("Output =", output)


# -------------------------------
# 2. Multi Layer Network
# -------------------------------

inputs = np.array([1, 2])

weights_hidden = np.array([
    [0.5, 0.4],
    [0.3, 0.2]
])

weights_output = np.array([0.6, 0.7])

hidden = np.dot(inputs, weights_hidden)
output = np.dot(hidden, weights_output)

print("\n2. Multi Layer Network")
print("Hidden Layer Output =", hidden)
print("Final Output =", output)


# -------------------------------
# 3. Recurrent Network
# -------------------------------

input_value = 1
previous_state = 0

weight_input = 0.5
weight_recurrent = 0.8
bias = 0.1

new_state = (
    input_value * weight_input
    + previous_state * weight_recurrent
    + bias
)

print("\n3. Recurrent Network")
print("New State =", new_state)

