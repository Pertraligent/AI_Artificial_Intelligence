'''Định nghĩa 2 hàm f1() và f2() cho phép tính gradients của các giá trị đầu vào dinputs bằng 2 cách:
- Sử dụng hàm backpropagation của Activation_Softmax_Loss_CategoricalCrossEntropy().
- Lần lượt sử dụng hàm backpropagation của Loss_CategoricalCrossentropy(Loss) &
Activation_SoftMax().
Dùng hàm timeit() để đo thời gian tính toán của f1 và f2 (VD: timeit(lambda: f1(), number =
10000)). Kết luận.'''

# Test the combined backward and compare with the result obtained when applying 2 functions separately
# Compare the executing time between the 2 methods
import numpy as np
import Library.Lib_Activation as activation # CE: Categorical Entropy
import Library.Lib_Loss as loss_CE # CE: Categorical Entropy
from timeit import timeit
# Given softmax_outputs and class_targets
softmax_outputs = np.array([[0.7, 0.1, 0.2],
                            [0.1, 0.5, 0.4],
                            [0.02, 0.9, 0.08]])
class_targets = np.array([0, 1, 1])

# Method 1: Use the combined function
# Create instances of Activation_Softmax and Loss_CategoricalCrossentropy
def f1():
    softmax_loss = activation.Activation_Softmax_Loss_CategoricalCrossEntropy()
    softmax_loss.backward(softmax_outputs, class_targets)
    dvalues1 = softmax_loss.dinputs
    
# Method 2: Use 2 functions Activation and Loss separately
def f2():
    activation_function = activation.Activation_SoftMax()
    activation_function.output = softmax_outputs
    loss = loss_CE.Loss_CategoricalCrossentropy()
    loss.backward(softmax_outputs, class_targets)
    activation_function.backward(loss.dinputs)
    dvalues2 = activation_function.dinputs

t1 = timeit(lambda: f1(), number = 10000)
t2 = timeit(lambda: f2(), number = 10000)
print("t1, t2:", t1, t2)
print("t2 / t1:", t2/t1)
print("")
print("The combined function is much faster !")