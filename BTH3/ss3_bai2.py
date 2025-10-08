''' Sử dụng hàm random để tạo giá trị trọng số và bias ngẫu nhiên'''

import numpy as np
import Library.Lib_Dense as dense # type: ignore

inputs = [[1,3]]

# #layer 1
# cols1 = len(inputs[0])    

# layer1 = 3
# weights1 = np.random.randint(low=-10, high=10, size=(layer1,cols1))
# weights1 = np.array(weights1).T
# biases1 = np.random.randint(low=-10, high=10, size=(1,layer1))

# output1 = np.dot(inputs,weights1) + biases1

# # layer 2
# cols2 = len(output1[0])    

# layer2 = 3
# weights2 = np.random.randint(low=-10, high=10, size=(layer2,cols2))
# weights2 = np.array(weights2).T
# biases2 = np.random.randint(low=-10, high=10, size=(1,layer2))

# output2 = np.dot(output1,weights2) + biases2
Dense1 = dense.DenseT(inputs,3)
Dense1.forward(inputs)


Dense2 = dense.DenseT(Dense1.output,3)
Dense2.forward(Dense1.output)


print('inputs\n', inputs)

print('weights1\n', Dense1.weights)
print('biases1\n', Dense1.biases)
print('output1\n', Dense1.output)

print('weights2\n', Dense2.weights)
print('biases2\n', Dense2.biases)
print('output2\n', Dense2.output)
