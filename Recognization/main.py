import streamlit as st
import base64
from PIL import Image, ImageOps

import os
import keras
from keras.models import load_model
import tensorflow as tf
import numpy as np
# # ---------- CẤU HÌNH GIAO DIỆN ---------------------
# st.set_page_config(
#     page_title="Xuân Hoàng - 22146311",
#     layout="centered",
#     initial_sidebar_state="expanded",
# )

# st.markdown("""
# <style>
# html, body, [class*="css"]  { color: #ffffff !important; }
# h1, h2, h3, h4, h5, h6, p, span, label, div, button, input, textarea { color: #ffffff !important; }
# hr { border-top: 2px solid #bbb; }
# </style>
# """, unsafe_allow_html=True)
# # ---------- HEADER CHÍNH ----------------------------
# st.image("Khoa_CKM.jpg")
# col1, col2 = st.columns([1, 5])
# with col1:
#     st.text(" ")
# with col2:
#     st.markdown("""
#         <div style='text-align: center; line-height: 1.3;'>
#             <h2 style='margin-bottom: 0;'>Trường Đại học Sư Phạm Kỹ Thuật</h2>
#             <h4 style='margin-top: 0;'>Khoa Cơ Khí Chế Tạo Máy</h4>
#         </div>
#         <div style='text-align: right; font-size:16px;'>
#             <strong>Trần Xuân Hoàng - 22146311</strong> 
#         </div>
#         <div style='text-align: right; font-size:16px;'>
#         </div>
#         <hr style='border-top: 2px solid #bbb;' />
#     """, unsafe_allow_html=True)
# background_image_path = "Background_filnal.jpg"
# background_base64 = base64.b64encode(open(background_image_path, "rb").read()).decode()
# st.markdown(
#     f"""
#     <style>
#     .stApp {{
#         background-image: url("data:image/jpg;base64,{background_base64}");
#         background-size: cover;
#         background-position: center;
#         background-attachment: fixed;
#     }}
#     </style>
#     """,
#     unsafe_allow_html=True
# )

###########################################################
# ================== MODEL & HÀM DỰ ĐOÁN ==================
animal_names = ['bird', 'crab', 'other']
vn_labels = {'bird': 'chim', 'crab': 'cua', 'other': 'other'}
RESCALE_INPUT = False
model = load_model('D:/Documents/OpencvApp/AI_Artificial_Intelligence/Trained_Data/kinds_Human1.keras')
IMG_SIZE = (180, 180)
# Nhiệt độ cho softmax ( >1 làm mềm, <1 làm sắc )
TEMPERATURE = 1.00
# THRESHOLD = 0.80  # 90%
# chia threshold 
CLASS_THRESHOLDS = {
    'bird': 0.70,
    'crab': 0.70,
    'other': 0.00,
}
# chênh leeech độ chính xác khi dự đoán giữa các class
MARGIN_MIN = 0.05
# entropi dự đoán 
ENTROPY_MAX_ACCEPT = 1.00 # H=−i∑​pi​log(pi​)
# TTA – Test Time Augmentation
USE_TTA = True
TTA_FLIPS = [False, True]
TTA_ROT_DEG = [0, -10, 10]
TTA_BC = [(1.0, 1.0), (1.05, 0.98)]

# Hàm mở và resize ảnh
# def load_and_resize(path, size=(256, 256)):
#     img = Image.open(path)
#     img = img.resize(size)
#     return img

# def load_and_resize(path, size=(256, 256)):
#     img = Image.open(path).convert('RGB')  # ép về 3 kênh
#     img = img.resize(size, resample=Image.BILINEAR)
#     return img

def load_and_resize(path, size=(256, 256)):
    with Image.open(path) as img:
        img = img.convert('RGB')  # ép 3 kênh
        img = img.resize(size, resample=Image.BILINEAR)
    return img

# ================== TIỆN ÍCH INFER ==================
def is_logits_or_probs(vec: np.ndarray) -> str:
    s = float(np.sum(vec))
    return "probs" if (0.99 <= s <= 1.01 and np.all(vec >= -1e-6)) else "logits"

def apply_temperature(vec: np.ndarray, temperature: float, vec_type: str) -> np.ndarray:
    if abs(temperature - 1.0) < 1e-6:
        return (tf.nn.softmax(vec).numpy() if vec_type == "logits"
                else vec / max(vec.sum(), 1e-12))
    if vec_type == "logits":
        return tf.nn.softmax(vec / temperature).numpy()
    # pseudo-temperature cho probs
    z = np.power(np.clip(vec, 1e-12, 1.0), 1.0 / temperature)
    return z / max(z.sum(), 1e-12)

def entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))

def gen_tta_images(base_img: Image.Image) -> list[Image.Image]:
    """Sinh các biến thể TTA (flip, rotate, brightness/contrast)."""
    if not USE_TTA:
        return [base_img.resize(IMG_SIZE, resample=Image.BILINEAR)]
    out = []
    for flip in TTA_FLIPS:
        for rot in TTA_ROT_DEG:
            for (b, c) in TTA_BC:
                im = base_img.copy()
                if flip:
                    im = ImageOps.mirror(im)
                if rot != 0:
                    im = im.rotate(rot, resample=Image.BILINEAR, expand=False)
                im = im.resize(IMG_SIZE, resample=Image.BILINEAR)
                if (b, c) != (1.0, 1.0):
                    arr = np.array(im, dtype=np.float32)
                    arr = np.clip(arr * b, 0, 255)
                    m = arr.mean()
                    arr = (arr - m) * c + m
                    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
                out.append(im)
    return out

def decide_with_rules(probs: np.ndarray):
    """Gate theo entropy, margin, threshold theo lớp."""
    order = np.argsort(-probs)
    top1, top2 = int(order[0]), int(order[1])
    p1, p2 = float(probs[top1]), float(probs[top2])
    name1 = animal_names[top1]
    H = entropy(probs)
    margin = p1 - p2

    # 1) entropy gate (mơ hồ toàn cục)
    if H > ENTROPY_MAX_ACCEPT:
        return 'other', p1, {'entropy': H, 'margin': margin, 'reason': 'high_entropy'}
    # 2) margin gate (lưỡng lự giữa 2 lớp đầu)
    if margin < MARGIN_MIN:
        return 'other', p1, {'entropy': H, 'margin': margin, 'reason': 'low_margin'}
    # 3) threshold theo lớp
    thr = CLASS_THRESHOLDS.get(name1, 0.90) # 0.8
    if name1 in ('bird', 'crab') and p1 >= thr:
        return name1, p1, {'entropy': H, 'margin': margin, 'reason': 'pass'}
    # fallback
    return 'other', p1, {'entropy': H, 'margin': margin, 'reason': 'below_class_threshold'}

# ================== HÀM DỰ ĐOÁN (ĐÃ NÂNG CẤP) ==================
# def classify_images(image_path: str) -> str:
#     # load ảnh bằng hàm sẵn có, ép size khớp model
#     try:
#         base_img = load_and_resize(image_path, size=IMG_SIZE)
#     except Exception:
#         return "anh lỗi hoặc không đọc được."

#     # sinh ảnh TTA
#     tta_imgs = gen_tta_images(base_img)

#     # tạo batch
#     batch = np.stack([np.array(im, dtype=np.float32) for im in tta_imgs], axis=0)
#     if RESCALE_INPUT:
#         batch = batch / 255.0

#     # predict
#     preds = model.predict(batch, verbose=0)     # (N, 3) logits hoặc probs
#     vec_type = is_logits_or_probs(preds[0])
#     probs_list = [apply_temperature(preds[i], TEMPERATURE, vec_type) for i in range(preds.shape[0])]
#     probs = np.mean(np.stack(probs_list, axis=0), axis=0)
#     probs = probs / max(probs.sum(), 1e-12)     # normalize an toàn

#     # quyết định theo rule
#     name, p1, meta = decide_with_rules(probs)
#     percent = round(p1 * 100, 2)
#     if name == 'other':
#         return f"Kết luận: {vn_labels['other']} (niềm tin {percent}%, lí do: {meta['reason']})"
#     else:
#         return f"Đây là: {vn_labels[name]} (niềm tin {percent}%)"



def classify_images(image_path: str) -> str:
    input_image = tf.keras.utils.load_img(image_path, target_size=(180, 180))
    input_image_array = tf.keras.utils.img_to_array(input_image)
    input_image_exp_dim = tf.expand_dims(input_image_array, 0)

    predictions = model.predict(input_image_exp_dim, verbose=0)
    probs = tf.nn.softmax(predictions[0]).numpy()
    max_prob = float(np.max(probs))
    max_idx = int(np.argmax(probs))
    percent = round(max_prob * 100, 3)

    if max_prob < 0.8:
        return f"Kết luận: other (niềm tin dự đoán: {percent}%)"
    else:
        label = animal_names[max_idx]
        return f"Đây là: {label} (niềm tin dự đoán: {percent}%)"

# ================== UPLOADER ==================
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


# ------------------- FOOTER ------------------- #
st.markdown("---")
st.markdown("""
<div class="fade-in" style="text-align: center; color: #666666; margin-top: 50px;">
    <p> Trần Xuân Hoàng - 22146311</p>
    <p>Khoa Cơ khí Chế tạo máy - ĐH Sư phạm Kỹ thuật TP.HCM</p>
</div>
""", unsafe_allow_html=True)