'''Viết đoạn chương trình tính accuracy như sau:
1. Cho ví dụ về dữ kiệu output theo dạng batch
2. Cho ví dụ về vec-tơ Label
3. Từ các Vec-tơ output, tính vec-tơ dự đoán
4. So sánh vec-tơ dự đoán và vec-tơ Label và điền vào mảng giá trị so sánh (chỉ nhận giá trị 0 (T)
hoặc 1 (F)), từ đó tính accuracy bằng phép tính trung bình của mảng so sánh này (có thể dùng hàm
np.mean).'''

import numpy as np
import matplotlib.pyplot as plt
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Points as point # type: ignore
import Library.Lib_Activation as act # type: ignore
import Library.Lib_Loss as loss #type: ignore

n_points = 100
Traning_Data = point.Spiral(n_points,3,2)
label = Traning_Data.L

plt.scatter(Traning_Data.P[:, 0], Traning_Data.P[:, 1], c=Traning_Data.L, s=40,
cmap=plt.cm.Spectral)
plt.show()

# Neurons Layer 
denses1 = layer.Dense(2,30)
act1 = act.relu()

denses2 = layer.Dense(30,64)

denses3 = layer.Dense(64,100)

denses4 = layer.Dense(100,3)
act4 = act.softmax()

# Forward pass
denses1.forward(Traning_Data.P)
act1.forward(denses1.output)

denses2.forward(act1.output)

denses3.forward(denses2.output)

denses4.forward(denses3.output)
act4.forward(denses4.output)


#loss_function
loss_function = loss.CategoricalCrossentropy()
loss_CCE = loss_function.calculate(act4.output,label)
predictions = np.argmax(act4.output,axis=1)

accuracy = np.mean(predictions == label)

#np.set_printoptions(threshold=np.inf)
print("predictions vector:")
print(predictions)
print("label vector:")
print(label)
print(f'Categorical Cross Entropy loss: {loss_CCE:.2f}')
print(f'Accuracy: {accuracy:.2f}')

# Visualization of estimated data (2D): (after 1 forward pass)
plt.scatter(Traning_Data.P[:, 0], Traning_Data.P[:, 1], c=predictions, s=40,
cmap=plt.cm.Spectral)
plt.show()