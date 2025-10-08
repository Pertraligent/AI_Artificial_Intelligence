import numpy as np
# Passed in gradient from the next layer
# for the purpose of this example we're going to use
# an array of an incremental gradient values
dvalues = np.array([[1, 1, 1],
                    [2, 2, 2],
                    [3, 3, 3]])
# 2 sets of inputs (samples)
inputs = np.array([[1, 2, 3, 2.5],
                   [2, 5, -1, 2],
                   [-1.5, 2.7, 3.3, -0.8]])
# 3 sets of weights, 1 set for each neuron
# 4 inputs --> 4 weights
# The weights martix is transposed for multiplication
weights = np.array([[0.2, 0.8, -0.5, 1],
                    [0.5, -0.91, 0.26, -0.5],
                    [-0.26, -0.27, 0.17, 0.87]]).T
# 1 bias for each neuron
# row vector with shape (1, neurons)
biases = np.array([[2, 3, 0.5]])

print("Initial weights and biases:")
print("Weights:")
print(weights)
print("Biases:")
print(biases)
# Forward pass
layer_outputs = np.dot(inputs, weights) + biases # Dense layer forward pass
ReLU_outputs = np.maximum(0, layer_outputs) # ReLU activation
print("1st forward pass -- outputs:")
print(ReLU_outputs)
# Optimize and back-propagate
# Compute ReLU derivatives with respect to input values
dReLU = ReLU_outputs.copy()
dReLU[layer_outputs <= 0] = 0
dReLU = dReLU * dvalues
# Compute dinputs & dweights & dbiases
dinputs = np.dot(dReLU,weights.T)
dweights = np.dot(inputs.T,dReLU)
dbiases = np.sum(dReLU, axis=0, keepdims=True)
# Update Parameters with a LR
weights += -0.001*dweights
biases += -0.001*dbiases
print("")
print("Backpropagation -- Update Weights & Biases:")
print("New Weights:")
print(weights)
print("New Biases:")
print(biases)
# Forward pass
layer_outputs = np.dot(inputs, weights) + biases # Dense layer forward pass
ReLU_outputs = np.maximum(0, layer_outputs) # ReLU activation
print("2nd forward pass -- New outputs:")
print(ReLU_outputs)