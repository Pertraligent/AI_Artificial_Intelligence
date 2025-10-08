'''Viết 1 chương trình python cho phép khởi tạo 1 dataset hình spiral gồm 3 classes. Thiết lập 1
mạng neuron gồm 2 neurons ngõ vào, 1 lớp trung gian với 3 neurons, và lớp neuron ngõ ra với 3
neurons. Hàm activation của lớp neuron trung gian là ReLU. Hàm activation của lớp neuron ngõ ra
là Activation_Softmax_Loss_CategoricalCrossEntropy (cho phép tính đồng thời Loss).
Thực hiện lan truyền thẳng 1 lần. Tính và in ra màn hình giá trị của loss và accuracy.
Thực hiện lan truyền ngược 1 lần. Tính và in ra màn hình giá trị của các vec-tơ dweights và dbiases.'''
# Full test of backpropagation (1 pass)
import numpy as np
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Activation as activation # type: ignore
import Library.Lib_Points as point # type: ignore
import matplotlib.pyplot as plt

n_points = 1000
Training_Data = point.Spiral(n_points,3,2)
# Visualization of data (2D):
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=Training_Data.L, s=40,
cmap=plt.cm.Spectral)
plt.show()

# Create 1st layer with 2 inputs and 3 outputs
layer1 = layer.Dense(2,3)
# Create activation function for the 1st layer
activation1 = activation.Activation_ReLU()

# Create 2nd layer with 3 more neurons. Here we already have 3 inputs from the 1st layer
layer2 = layer.Dense(3,3)
# Create the combined function loss + activation for the 2nd layer
loss_activation2 = activation.Activation_Softmax_Loss_CategoricalCrossEntropy()

# Perform a forward pass
layer1.forward(Training_Data.P)
activation1.forward(layer1.output)
layer2.forward(activation1.output)

# Calculate loss
loss = loss_activation2.forward(layer2.output,Training_Data.L)

#print(loss_activation2.output)
# Calculate accuracy
predictions = np.argmax(loss_activation2.output, axis = 1)
if len(Training_Data.L.shape) == 2:
    Training_Data.L = np.argmax(Training_Data.L, axis = 1)
accuracy = np.mean(predictions == Training_Data.L)

# Perform a backward pass
loss_activation2.backward(loss_activation2.output,Training_Data.L)
layer2.backward(loss_activation2.dinputs)
activation1.backward(layer2.dinputs)
layer1.backward(activation1.dinputs)
# Print gradients of weights and biaises

print("accuracy:", accuracy)
print("loss:", loss)
print("Layer1: dweights")
print(layer1.dweights)
print("Layer1: dbiases")
print(layer1.dbiases)
print("Layer2: dweights")
print(layer2.dweights)
print("Layer2: dbiases")
print(layer2.dbiases)