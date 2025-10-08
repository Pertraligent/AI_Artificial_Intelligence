'''Viết chương trình cho phép load và hiển thị file hình ảnh của thư viện Fashion của MNIST'''

# Example of Classification with Big Data Set
# Visualize the images of the dataset
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
image_data = cv2.imread('D:/Documents/AI/Fashion_Mnist_Images/train/4/0011.png',cv2.IMREAD_UNCHANGED)
np.set_printoptions(linewidth=200)
print(image_data)
plt.imshow(image_data)
#plt.imshow(image_data,cmap = 'gray') # use color filtering
plt.show()