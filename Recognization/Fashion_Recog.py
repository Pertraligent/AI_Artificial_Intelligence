'''Load model and test'''

import os
import streamlit as st
import tensorflow as tf
import numpy as np
import Library.Lib_MNIST as dataset # type: ignore
import Library.Lib_Activation as activation # type: ignore
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Optimizer as optimization # type: ignore
import Library.Lib_Model as NNModel # type: ignore
import Library.Lib_Loss as loss_function
import Library.Lib_Accuracy as accuracy # type: ignore
import cv2
st.header('ANN Model - MNIST Fashion')
Items = ['Pull', 'Jean', 'Pull with long arm', 'Dress', 'Men Jacket', 'Highheels', 'Women shirts', 'Men shoe', 'Women handbag', 'Boots']
#####################################################
image_data =cv2.imread('D:/Documents/AI/Images/Fashion_Mnist_Images/test/0/0001.png',cv2.IMREAD_UNCHANGED)
X = []
X.append(image_data)
X = np.array(X)
X= dataset.scale(X,-1,1)
X = dataset.flatten(X)
model1 = NNModel.Model()
model1.add(layer.Layer_Dense_Regularization(X.shape[1],128))
model1.add(activation.Activation_ReLU())
#model.add(layer.Dense_Dropout(0.1))
model1.add(layer.Layer_Dense_Regularization(128,128))
model1.add(activation.Activation_ReLU())
model1.add(layer.Layer_Dense_Regularization(128,10))
model1.add(activation.Activation_Linear())
model1.set(
    loss = activation.Activation_Softmax_Loss_CategoricalCrossEntropy(),
    optimizer = optimization.Optimizer_Adam(learning_rate = 0.01, decay = 1e-4),
    accuracy = accuracy.Accuracy_Categorical()
    )
model1.finalize()
print("Loading model ...")

model1.load_parameters('D:/Documents/AI/Fashion_Mnist_Images/MNIST_fashion.parms')
# model1.load_parameters('/home/thanh/ros2_ws/src/thanh_python/thanh_python/AI_Artificial_Intelligence/Trained_Data/MNIST_fashion.parms')

print("Model loaded !")
#####################################################
def classify_images(image_path):
    output = model1.forward(X)
    predictions = np.argmax(output, axis = 1)
    outcome = f'This is object class {predictions}: ' + Items[predictions[0]]
    return outcome

uploaded_file = st.file_uploader('Vui lòng tải lên 1 hình ảnh')
if uploaded_file is not None:
    with open(os.path.join('D:/Documents/AI/Fashion_Mnist_Images/test', uploaded_file.name),'wb') as f:
        f.write(uploaded_file.getbuffer())
    st.image(uploaded_file, width = 200)
    # Read bytes from file object
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    # Decode the image
    image_data = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    #image_data = cv2.imread(uploaded_file,cv2.IMREAD_UNCHANGED)
    X = []
    X.append(image_data)
    X = np.array(X)
    X= dataset.scale(X,-1,1)
    X = dataset.flatten(X)
    st.markdown(classify_images(X))