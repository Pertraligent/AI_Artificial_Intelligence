import os
import keras
from keras.models import load_model
import streamlit as st
import tensorflow as tf
import numpy as np

st.header('CNN Model - Dogs')
class_names = ['beagle', 'bulldog', 'dalmatian', 'german-shepherd', 'husky', 'labrador-retriever', 'poodle', 'rottweiler']

model = load_model('D:/Documents/OpencvApp/AI/Trained_Data/kinds_Dogs.keras')
# model = load_model('/home/thanh/ros2_ws/src/thanh_python/thanh_python/AI_Artificial_Intelligence/Trained_Data/kinds_Dogs.keras')

def classify_images(image_path):
    input_image = tf.keras.utils.load_img(image_path, target_size=(180,180))
    input_image_array = tf.keras.utils.img_to_array(input_image)
    input_image_exp_dim = tf.expand_dims(input_image_array,0)

    predictions = model.predict(input_image_exp_dim)
    result = tf.nn.softmax(predictions[0])
    outcome = 'Đây là : ' + class_names[np.argmax(result)] + ' (Độ tin cậy (Correct confidence) của dự đoán là : ' + str(np.round(max(result)*100, 2)) + ')'
    return outcome

uploaded_file = st.file_uploader('Vui lòng tải lên 1 hình ảnh')
if uploaded_file is not None:
    # with open(os.path.join('Samples', uploaded_file.name), 'wb') as f:
    #     f.write(uploaded_file.getbuffer())
    
    st.image(uploaded_file, width = 200)

    st.markdown(classify_images(uploaded_file))

