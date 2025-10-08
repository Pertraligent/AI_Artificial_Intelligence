'''Viết 1 đoạn chương trình Python cho phép khởi tạo 3 classes điểm xoắn ốc với thư viện
Points.py. Viết đoạn code cho phép train dữ liệu đã khởi tạo. Thuật toán sử dụng hàm tối
ưu Adam để update thông số của mô hình NN.'''

# Example of Training in loop: running for 10000 times
import numpy as np
import Lib_Activation as activation # type: ignore
import Lib_Dense as layer # type: ignore
import Lib_Optimizer as optimizer # type: ignore
import Lib_Points as point # type: ignore
import matplotlib.pyplot as plt

n_points = 500
n_classes = 3
Training_Data = point.Spiral(n_points,n_classes,2)

# Create the NN with 2 inputs, 2 hidden layers (32 neurons) and 3 outputs:
Dense1 = layer.Dense(2,64)
activation1 = activation.Activation_ReLU()
Dense_dropout1 = layer.Dense_Dropout(0.0)
Dense2 = layer.Dense(64,64)
activation2 = activation.Activation_ReLU()
Dense_dropout2 = layer.Dense_Dropout(0.0)
Dense3 = layer.Dense(64,n_classes)
loss_activation = activation.Activation_Softmax_Loss_CategoricalCrossEntropy()

# Create the optimizer (to updates the NN's weights and biases)
momentum = 0.4
# Adam parameters
learning_rate = 0.1
decay = 1e-4
#decay = 0
epsilon = 1e-7
beta1 = 0.5
beta2 = 0.9
#optimizer = optimizer.Optimizer_SGD_Decay_Momentum(learning_rate,decay,momentum)
optimizer = optimizer.Optimizer_Adam(learning_rate, decay, epsilon, beta1, beta2)
# Train in loop
for epoch in range(10001):
    # Perform a forward pass
    Dense1.forward(Training_Data.P)
    activation1.forward(Dense1.output)
    Dense_dropout1.forward(activation1.output)
    Dense2.forward(Dense_dropout1.output)
    activation2.forward(Dense2.output)
    Dense_dropout2.forward(activation2.output)
    Dense3.forward(Dense_dropout2.output)
    # Calculate loss & accuracy
    loss = loss_activation.forward(Dense3.output, Training_Data.L)
    predictions = np.argmax(loss_activation.output, axis = 1)
    if len(Training_Data.L.shape) == 2:
        Training_Data.L = np.argmax(Training_Data.L, axis=1)
    accuracy = np.mean(predictions == Training_Data.L)
    # print if epoch % 100 = 0
    if not epoch % 100:
        print(f'epoch: {epoch}, ' +
            f'acc: {accuracy:.3f}, ' +
            f'loss: {loss:.3f} ' +
            f'LR: {optimizer.current_learning_rate:.03f}')
    # Back propagation
    loss_activation.backward(loss_activation.output,Training_Data.L)
    Dense3.backward(loss_activation.dinputs)
    Dense_dropout2.backward(Dense3.dinputs)
    activation2.backward(Dense_dropout2.dinputs)
    Dense2.backward(activation2.dinputs)
    Dense_dropout1.backward(Dense2.dinputs)
    activation1.backward(Dense_dropout1.dinputs)
    Dense1.backward(activation1.dinputs)
    # Update weights and biases using optimizer
    optimizer.pre_update_params()
    optimizer.update_params(Dense1)
    optimizer.update_params(Dense2)
    optimizer.update_params(Dense3)
    optimizer.post_update_params()
# Final result of classification of data
print(predictions) # Contain the information of classification of the NN
print(Training_Data.L) # The training result vector
# Visualization of data (2D):
plt.figure(1)
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=Training_Data.L,
s=20, cmap=plt.cm.Spectral)
plt.title("Training data")
plt.figure(2)
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=predictions, s=20,
cmap=plt.cm.Spectral)
plt.title("Data predicted by the NN")
plt.show()