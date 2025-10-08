'''test ss8_bai8'''

import os
import streamlit as st
import tensorflow as tf
import numpy as np
import Library.Lib_MNIST as dataset # type: ignore
import cv2
import Library.Lib_RF_Model as model
import Library.Lib_RF as rf
st.header('ANN Model - MNIST Digit')
Items = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
#####################################################
image_data =cv2.imread('D:/Documents/AI/Images/MNIST_digit_dataset/test/0/1.png',cv2.IMREAD_UNCHANGED)
X = []
X.append(image_data)
X = np.array(X)
X= dataset.scale(X,-1,1)
X = dataset.flatten(X)
print("Loading model ...")
forest = model.load_model('MNIST_digit_RF.pkl')
print("Model loaded !")
#####################################################
def classify_images(image_path):
    output = rf.predict_forest(X, forest)
    print("Output: ")
    print(output)
    # output = model.forward(X)
    # predictions = np.argmax(output, axis = 1)
    outcome = f'This is object class {output}: ' + Items[output[0]]
    return outcome
uploaded_file = st.file_uploader('Vui lòng tải lên 1 hình ảnh')
if uploaded_file is not None:
    with open(os.path.join('MNIST_digit_dataset/test', uploaded_file.name), 'wb') as f:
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