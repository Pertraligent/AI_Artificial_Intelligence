''' Trong chương trình Python, viết 1 đoạn code khởi tạo 1 mạng Nơ-ron gồm 2 ngõ vào, 2 lớp
Nơ-ron, lớp thứ nhất có 3 nơ-ron và lớp thứ 2 cũng là lớp output có 3 nơ-ron ngõ ra (tượng trưng
cho 3 class dữ liệu). Hàm activation của lớp thứ nhất là ReLU, hàm activation của lớp thứ 2 là
SoftMax. Khởi tạo dữ liệu xoắn ốc, sử dụng Class Points đã tạo ở câu 2. Đưa dữ liệu của dataset
vừa khởi tạo vào đầu vào của mạng NN. Thực hiện feedforward (tính các ngõ ra ở tất cả các lớp).
Quan sát các giá trị ở ngõ ra cuối cùng. Kết luận. '''

import numpy as np
import matplotlib.pyplot as plt
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Points as point # type: ignore
import Library.Lib_Activation as act # type: ignore
n_points = 1000
Traning_Data = point.Spiral(n_points,3,2)
# Visualization of data (2D):
plt.scatter(Traning_Data.P[:, 0], Traning_Data.P[:, 1], c=Traning_Data.L, s=40,
cmap=plt.cm.Spectral)
plt.show()

# Neurons Layer 1
denses1 = layer.Dense(2,3)
act1 = act.relu()

# Neurons Layer 2
denses2 = layer.Dense(3,3)
act2 = act.softmax()

# Forward pass
denses1.forward(Traning_Data.P)
act1.forward(denses1.output)
denses2.forward(act1.output)
act2.forward(denses2.output)
print(act2.output[:10])
# print(act2.output)


