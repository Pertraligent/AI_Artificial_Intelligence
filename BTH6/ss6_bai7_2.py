'''Viết 1 đoạn chương trình python
cho phép tải mô hình (load model) khi cần sử dụng.'''

import numpy as np
import Library.Lib_Activation as activation # type: ignore
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Optimizer as optimization # type: ignore
import Library.Lib_Points as point # type: ignore
import matplotlib.pyplot as plt
import Library.Lib_Model as NNModel # type: ignore
import Library.Lib_Loss as loss_function # type: ignore
import Library.Lib_Accuracy as accuracy # type: ignore
# Create Test - Data
n_points = 1000
Test_Data = point.Spiral(n_points,3,2)
############################################ Test the NN now
##################################################33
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
print("Loading model ...")
model1.load_parameters('/home/thanh/ros2_ws/src/thanh_python/thanh_python/AI/spiral.parms')
print("Model loaded !")
print("Display the test data ...")
output1 = model1.forward(Test_Data.P)
predictions1 = np.argmax(output1, axis = 1)
# Visualization of data (2D):
plt.figure(1)
plt.scatter(Test_Data.P[:, 0], Test_Data.P[:, 1], c=Test_Data.L, s=20,
cmap=plt.cm.Spectral)
plt.title("Test data")
plt.show()
print("Now, forward pass the test data ...")
plt.figure(2)
plt.scatter(Test_Data.P[:, 0], Test_Data.P[:, 1], c=predictions1, s=20,
cmap=plt.cm.Spectral)
plt.title("Prediction by the NN on the test data")
plt.show()