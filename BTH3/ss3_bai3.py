'''Cho vec-tơ ngõ ra của hàm softmax activation là: softmax_output = [0.7,0.1,0.2]
Viết chương trình cho phép tính gradient của hàm softmax activation.
Trong Class Softmax Activation, viết thêm hàm Backward cho việc thực hiện lan truyền ngược cho
hàm này. Hàm số này nhận đầu vào là dvalues (tín hiệu gradient lan truyền ngược) và trả giá trị ngõ
ra là dinputs (gradient của tính hiệu ngõ vào).'''

import numpy as np
# Softmax Activation Class Definition
class Activation_SoftMax():
#Forward pass:
    def forward(self,inputs):
        #Get unnormalized probabilities
        exp_values = np.exp(inputs - np.max(inputs, axis = 1,keepdims=True))
        self.exp_values = exp_values
        #Normalized them for each sample
        probabilities = exp_values / np.sum(exp_values, axis = 1, keepdims=True)
        self.output = probabilities
    # Backward pass:
    def backward(self,dvalues):
        # Create uninitialized array
        self.dinputs = np.empty_like(dvalues)
        # Enumerate outputs and gradients
        for index, (single_output,single_dvalues) in enumerate(zip(self.output,dvalues)):
        # Flatten ouput array
            single_output = single_output.reshape(-1,1)
        # Calculate the Jacobian Matrix of the output
        jacobian_matrix = np.diagflat(single_output) - np.dot(single_output,single_output.T)
        # Calculate sample-wise gradient
        # and add it to the array of sample gradients
        self.dinputs[index] = np.dot(jacobian_matrix,single_dvalues)