'''Trong chương trình Python, viết 1 đoạn code tạo 1 nơ-ron với 3 ngõ vào, 3 trọng số tương
ứng và 1 giá trị bias. Tính ngõ ra tương ứng và kiểm tra tính chính xác của gía trị ngõ ra'''


import numpy as np

neural = 3

inputs = [[1,2,3,4],
          [4,5,6,8],
          [7,8,9,1]]

# weights = [[1, 2, 3, 4],
#            [5, 6, 7, 8],
#            [9, 10, 11, 12]]

# biases = [2,3,0.5]
weights = np.random.randint(low=-10, high=10, size=(3,4))
weights = np.array(weights).T

# weights = np.random.randn(3,4)*10
biases = np.zeros((1,3))

outputs = np.dot(inputs,weights) + biases

print('inputs\n', inputs)

print('weights\n', weights)
print('biases\n', biases)
print('outputs\n', outputs)