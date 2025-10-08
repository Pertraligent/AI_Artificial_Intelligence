'''Viết chương trình Python cho phép khởi tạo các điểm theo đường thẳng với nhiễu trắng 
ngẫu nhiên. Sau khi khởi tạo xong, lưu tâp hợp các điểm này vào 1 file .csv.'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import Library.Lib_Points as point # type: ignore
import os

N=100
# x = np.zeros((N)) # data matrix (each row = single example)
# y = np.zeros((N)) # data matrix (each row = single example)

Training_Data = point.Line(N,1,2)
x = Training_Data.P[:,0]
y = Training_Data.P[:,1]

plt.scatter(x[:], y[:], c='blue', s=5, cmap=plt.cm.Spectral)
plt.show()

studytime = x
score = y
data = {
    'studytime': studytime,
    'score': score
}

print(data)
points = pd.DataFrame(data)
# Specify the file name
# file_name = './src/thanh_python/thanh_python/AI/points_line1.csv'


base_dir = os.path.dirname(os.path.abspath(__file__))  # thư mục AI
file_name = os.path.join(base_dir, "points_line1.csv")

points.to_csv(file_name, index=False)
print(f"DataFrame written to {file_name}")