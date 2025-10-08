'''Viết 1 đoạn chương trình Python cho phép tạo một model neural network và train dữ liệu
3 classes điểm xoắn ốc (tạo bởi thư viện Points.py). Truy xuất thông số của model mạng
nơ-ron đã được huấn luyện, sau đó khởi tạo 1 model mới và sử dụng hàm set_parameters
để thiết lập thông số. Test model vừa mới khởi tạo trên test_data. Kết luận. Có thể tham
khảo ví dụ bên dưới.'''
import numpy as np
import Library.Lib_Activation as activation # type: ignore
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Optimizer as optimization # type: ignore
import Library.Lib_Points as point # type: ignore
import matplotlib.pyplot as plt
import Library.Lib_Model as NNModel # type: ignore
import Library.Lib_Loss as loss_function
import Library.Lib_Accuracy as accuracy # type: ignore
n_points = 1000
Training_Data = point.Spiral(n_points,3,2)
Validation_Data = point.Spiral(n_points,3,2)
model = NNModel.Model()
model.add(layer.Layer_Dense_Regularization(2,64))
model.add(activation.Activation_ReLU())
model.add(layer.Dense_Dropout(0.1))
model.add(layer.Layer_Dense_Regularization(64,64))
model.add(activation.Activation_ReLU())
model.add(layer.Layer_Dense_Regularization(64,3))
model.add(activation.Activation_Linear())
model.set(
loss = activation.Activation_Softmax_Loss_CategoricalCrossEntropy(),
optimizer = optimization.Optimizer_Adam(learning_rate = 0.03, decay = 1e-4),
accuracy = accuracy.Accuracy_Categorical()
)
model.finalize()
model.train(Training_Data.P, Training_Data.L, epochs = 1000, print_every = 100, validation_data=(Validation_Data.P, Validation_Data.L))
parameters = model.get_parameters()
output = model.forward(Training_Data.P)
predictions = np.argmax(output, axis = 1)
# Visualization of data (2D):
plt.figure(1)
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=Training_Data.L,s=20, cmap=plt.cm.Spectral)
plt.title("Training data")
plt.figure(2)
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=predictions, s=20,
cmap=plt.cm.Spectral)
plt.title("Training Result")
plt.show()
############################################ Test the NN now
##################################################33
Test_Data = point.Spiral(n_points,3,2)
model1 = NNModel.Model()
model1.add(layer.Layer_Dense_Regularization(2,64))
model1.add(activation.Activation_ReLU())
model1.add(layer.Dense_Dropout(0.1))
model1.add(layer.Layer_Dense_Regularization(64,64))
model1.add(activation.Activation_ReLU())
model1.add(layer.Layer_Dense_Regularization(64,3))
model1.add(activation.Activation_Linear())
model1.set(
loss = activation.Activation_Softmax_Loss_CategoricalCrossEntropy(),
optimizer = optimization.Optimizer_Adam(learning_rate = 0.03, decay = 1e-4),
accuracy = accuracy.Accuracy_Categorical()
)
model1.finalize()
model1.set_parameters(parameters)
output1 = model1.forward(Test_Data.P)
predictions1 = np.argmax(output1, axis = 1)
# Visualization of data (2D):
plt.figure(3)
plt.scatter(Test_Data.P[:, 0], Test_Data.P[:, 1], c=Training_Data.L, s=20, cmap=plt.cm.Spectral)
plt.title("Test data")
plt.figure(4)
plt.scatter(Test_Data.P[:, 0], Test_Data.P[:, 1], c=predictions1, s=20,
cmap=plt.cm.Spectral)
plt.title("Test Data predicted by the NN")
plt.show()