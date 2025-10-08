'''Sử dụng mạng NN để giải quyết bài toán hồi quy tuyến tính cho 1 dữ liệu điểm
phân phối theo đường thẳng. So sánh kết quả với thuật toán Gradient Descent đã thực hiện
ở bài thực hành trước.'''

# Example of Regression Training
import numpy as np
import Lib_Loss as loss # type: ignore
import Lib_Activation as activation # type: ignore
import Lib_Dense as layer # type: ignore
import Lib_Optimizer as sgd_optimizer # type: ignore
import matplotlib.pyplot as plt
import Lib_Points as point # type: ignore
N = 1000
n_points = 1000
Training_Data = point.Line(n_points,1,2)
X = np.zeros((N,1))
y = np.zeros((N,1))
for i in range(N):
    X[i] = Training_Data.P[i,0]
    y[i] = Training_Data.P[i,1]
# Create the NN
Dense1 = layer.Dense(1,64)
activation1 = activation.Activation_ReLU()
Dense2 = layer.Dense(64,64)
activation2 = activation.Activation_ReLU()
Dense3 = layer.Dense(64,1)
activation3 = activation.Activation_Linear()
loss_function = loss.Loss_MeanSquaredError()
optimizer = sgd_optimizer.Optimizer_SGD_Decay_Momentum(1,1e-5,0.01)
#accuracy_precision = np.std(y)*0.5 # Compute the standard deviation of y
accuracy_precision = 2
print("accuracy precision",accuracy_precision)
# Training in loop
# print if epoch % 100 = 0
for epoch in range(5001):
    # Forward pass
    Dense1.forward(X)
    activation1.forward(Dense1.output)
    Dense2.forward(activation1.output)
    activation2.forward(Dense2.output)
    Dense3.forward(activation2.output)
    activation3.forward(Dense3.output)
    # Calculate loss & accuracy
    loss = loss_function.calculate(activation3.output,y)
    # Determine the accuracy
    predictions = activation3.output
    accuracy = np.mean(np.absolute(predictions - y) < accuracy_precision)
    if not epoch % 100:
        print(f'epoch: {epoch}, ' +
            f'acc: {accuracy:.3f}, ' +
            f'loss: {loss:.3f}, ' +
            f'LR: {optimizer.current_learning_rate:.3f}')
    if not epoch % 1000:
        plt.scatter(X, y, color = 'red', s=5)
        plt.scatter(X, activation3.output, color = 'blue', s=1)
        plt.plot(X,activation3.output)
        plt.show()
    # Backward passs
    loss_function.backward(activation3.output,y)
    activation3.backward(loss_function.dinputs)
    Dense3.backward(activation3.dinputs)
    activation2.backward(Dense3.dinputs)
    Dense2.backward(activation2.dinputs)
    activation1.backward(Dense2.dinputs)
    Dense1.backward(activation1.dinputs)
    # Update weights and biases using optimizer
    optimizer.pre_update_params()
    optimizer.update_params(Dense1)
    optimizer.update_params(Dense2)
    optimizer.update_params(Dense3)
    optimizer.post_update_params()
########################################## END OF TRAINING
################################################
#################################################################################
##########################
# Estimate the line
N2 = N//2
a = np.zeros((N2,1))
b = np.zeros((N2,1))
for i in range(N2):
    y1 = activation3.output[i]
    y2 = activation3.output[N-1-i]
    x1 = X[i]
    x2 = X[N-1-i]
    a[i] = (y2-y1)/(x2-x1)
    b[i] = 0.5*((y1 - a[i]*x1) + (y2 -a[i]*x2))
a_mean = np.mean(a)
b_mean = np.mean(b)
print("a:")
print(a)
print("b:")
print(b)
print(f'The estimated equation is: {a_mean:.2f}x + {b_mean:.2f}')
estimation = np.zeros((len(activation3.output),1))
for i in range(len(activation3.output)):
    estimation[i] = a_mean*X[i] + b_mean
plt.scatter(X, y, color = 'red', s=5)
plt.plot(X,activation3.output)
plt.plot(X,estimation, color = 'green')
plt.show()