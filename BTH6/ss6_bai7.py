'''Viết chương trình Python cho phép khởi tạo một mô hình (model) mạng neural. Huấn luyện
mạng neural đã khởi tạo và lưu mô hình (save model).'''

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
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=Training_Data.L,
s=20, cmap=plt.cm.Spectral)
plt.title("Training data")
plt.figure(2)
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=predictions, s=20,
cmap=plt.cm.Spectral)
plt.title("Training Result")
plt.show()
print("Saving model ...")
model.save_parameters('/home/thanh/ros2_ws/src/thanh_python/thanh_python/AI/spiral.parms')
print("Model saved !")