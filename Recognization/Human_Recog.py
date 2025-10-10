import os
import keras
from keras.models import load_model
import streamlit as st
import tensorflow as tf
import numpy as np

st.header('CNN Model - Human')
class_names = ['Africa', 'Asia', 'Europe', 'Others']

# model = load_model('D:/Documents/OpencvApp/AI/Trained_Data/kinds_Human1.keras')
model = load_model('/home/thanh/ros2_ws/src/thanh_python/thanh_python/AI_Artificial_Intelligence/Trained_Data/kinds_Human3.keras')

def classify_images(image_path):
    input_image = tf.keras.utils.load_img(image_path, target_size=(180,180))
    input_image_array = tf.keras.utils.img_to_array(input_image)
    input_image_exp_dim = tf.expand_dims(input_image_array,0)

    predictions = model.predict(input_image_exp_dim)
    result = tf.nn.softmax(predictions[0])
    st.write("Xác suất dự đoán:")
    for i in range(len(class_names)):
        st.write(f"{class_names[i]}: {result[i]*100:.2f}%")

    outcome = 'Đây là : ' + class_names[np.argmax(result)] + ' (Độ tin cậy (Correct confidence) của dự đoán là : ' + str(np.round(max(result)*100, 2)) + ')'
    return outcome

# uploaded_file = st.file_uploader('Vui lòng tải lên 1 hình ảnh')

# if uploaded_file is not None:
#     # with open(os.path.join('Samples', uploaded_file.name), 'wb') as f:
#     #     f.write(uploaded_file.getbuffer())
    
#     st.image(uploaded_file, width = 200)

#     st.markdown(classify_images(uploaded_file))

uploaded_file = st.file_uploader('Vui lòng tải lên 1 hình ảnh', type=['jpg', 'jpeg', 'png', 'webp'])
if uploaded_file is not None:
    os.makedirs('Samples', exist_ok=True)
    save_path = os.path.join('Samples', uploaded_file.name)

    # Lưu file và hiển thị
    with open(save_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())

    st.image(save_path, width=180)
    result_text = classify_images(save_path)
    st.markdown(f"### {result_text}")