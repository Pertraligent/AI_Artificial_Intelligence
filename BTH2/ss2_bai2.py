'''Viết chương trình Python cho phép đọc dữ liệu các điểm 2D từ file .csv sử dụng thư viện 
của panda'''

import pandas as pd
import matplotlib.pyplot as plt
import os

# Đọc dữ liệu từ file CSV (thay 'points.csv' bằng đường dẫn file của bạn)
script_dir = os.path.dirname(os.path.abspath(__file__))
file_name = os.path.join(script_dir, "points_line1.csv")
data = pd.read_csv(file_name)

# Chuyển dữ liệu thành numpy array (nếu cần xử lý toán học)
points = data.to_numpy()

for x, y in points:
    print(f"({x}, {y})")
    # Vẽ scatter plot các điểm
    plt.scatter(x, y, c= 'blue', s=5)

plt.show()
