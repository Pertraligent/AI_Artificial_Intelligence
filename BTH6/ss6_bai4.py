'''Viết 1 đoạn chương trình Python cho phép khởi tạo 3 classes điểm xoắn ốc với thư viện
Points.py. Viết đoạn code cho phép tạo một model neural network và train dữ liệu đã khởi
tạo với 1 mạng NN với 2 lớp Dense. Có thể tham khảo ví dụ mẫu bên dưới'''

import numpy as np
import Library.Lib_Activation as activation # type: ignore
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Optimizer as optimization # type: ignore
#import SGD_LRDecay_Momentum as sgd_optimizer # type: ignore
import Library.Lib_Points as point # type: ignore
import Library.Lib_Model as NNModel # type: ignore
import Library.Lib_Loss as loss_function
import Library.Lib_Accuracy as accuracy # type: ignore
import matplotlib.pyplot as plt
n_points = 1000
Training_Data = point.Spiral(n_points,3,2)
model = NNModel.Model()
model.add(layer.Layer_Dense_Regularization(2,64))
model.add(activation.Activation_ReLU())
model.add(layer.Layer_Dense_Regularization(64,64))
model.add(activation.Activation_ReLU())
model.add(layer.Layer_Dense_Regularization(64,3))
model.add(activation.Activation_Linear())
model.set(loss = activation.Activation_Softmax_Loss_CategoricalCrossEntropy(),
    optimizer = optimization.Optimizer_Adam(learning_rate = 0.02, decay = 1e-5),
    accuracy = accuracy.Accuracy_Categorical()
)
model.finalize()
model.train(Training_Data.P, Training_Data.L, epochs = 10000, print_every =100)
output = model.forward(Training_Data.P)
predictions = np.argmax(output, axis = 1)
# Visualization of data (2D):
plt.figure(1)
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=Training_Data.L, s=20, cmap=plt.cm.Spectral)
plt.title("Training data")
plt.figure(2)
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=predictions, s=20,
cmap=plt.cm.Spectral)
plt.title("Data predicted by the NN")
plt.show()