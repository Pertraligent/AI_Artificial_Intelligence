'''Viết chương trình cho phép tính backpropagation của 1 lớp neuron với 3 neurons và 4 ngõ vào.
Chương trình sẽ chạy lan truyền thẳng 1 lần (feedforward). Sau đó, thuật toán tính gradient của các
trọng số và bias, cập nhật lại các thông số này trước khi lan truyền thẳng 1 lần thứ 2. Kết luận'''

# Back Propagation Example 1
import numpy as np
x = [1, -2, 3] # input
w = [-3, -1, 2] # weights
b = 1 # bias
# Forward pass
xw0 = x[0] * w[0]
xw1 = x[1] * w[1]
xw2 = x[2] * w[2]
print(xw0, xw1, xw2, b)
z= xw0 + xw1 + xw2 + b # the value of the chain rule
#print(z)
# ReLU activation
output = max(z,0)
print("Output:", output)
#Back Propagation
print("Back Propagation ...")
# The derivative of the next layer is here 1.0
dvalue = 1.0
# The derivative of the ReLU / the chain rule z
dReLU_dz = dvalue * (1. if z > 0 else 0.)
print("dReLU:",dReLU_dz)
# Partial derivative of the sum, the chain rule
dsum_dxw0 = 1 # = dz_dxw0
dsum_dxw1 = 1 # = dz_dxw1
dsum_dxw2 = 1 # = dz_dxw2
dsum_db = 1
dReLU_dxw0 = dReLU_dz * dsum_dxw0
dReLU_dxw1 = dReLU_dz * dsum_dxw1
dReLU_dxw2 = dReLU_dz * dsum_dxw2
dReLu_db = dReLU_dz * dsum_db
print("Partial derivative of the sum (w0x0+w1x1+w2x2+b) following the chain rule(dReLU_dxw0, dReLU_dxw1, dReLU_dxw2, dReLu_db):")
print(dReLU_dxw0, dReLU_dxw1, dReLU_dxw2, dReLu_db)
# Partial derivative of the multiplication, the chain rule
dmul_dx0 = w[0]
dmul_dx1 = w[1]
dmul_dx2 = w[2]
dmul_dw0 = x[0]
dmul_dw1 = x[1]
dmul_dw2 = x[2]
dReLU_dx0 = dReLU_dxw0 * dmul_dx0
dReLU_dw0 = dReLU_dxw0 * dmul_dw0
dReLU_dx1 = dReLU_dxw1 * dmul_dx1
dReLU_dw1 = dReLU_dxw1 * dmul_dw1
dReLU_dx2 = dReLU_dxw2 * dmul_dx2
dReLU_dw2 = dReLU_dxw2 * dmul_dw2
print("Partial derivative of the multiplication (x*w) following the chain rule (dReLU_dxw0,dReLU_dxw1, dReLU_dxw2, dReLu_db):")
print(dReLU_dx0, dReLU_dw0,dReLU_dx1, dReLU_dw1,dReLU_dx2, dReLU_dw2)
# Determine the gradient vectors
dx = [dReLU_dx0, dReLU_dx1, dReLU_dx2] # gradient of inputs
dw = [dReLU_dw0, dReLU_dw1, dReLU_dw2] # gradient of weights
db = dReLu_db # gradient of bias
# Update the weights
print("Actual weights & bias:",w,b)
print("Update the weights & bias ...")
w[0] += -0.001*dw[0]
w[1] += -0.001*dw[1]
w[2] += -0.001*dw[2]
b += -0.001*db
print("New weights & bias:",w,b)
# Now, forward pass again !
print("Forward again !!!")
xw0 = x[0] * w[0]
xw1 = x[1] * w[1]                                 
xw2 = x[2] * w[2]
#print(xw0, xw1, xw2, b)
z= xw0 + xw1 + xw2 + b # the value of the chain rule
print("New ouput:",z)