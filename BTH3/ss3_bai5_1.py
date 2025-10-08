'''So sánh giá trị ngõ ra dvalues của lớp Neurons cuối cùng được tính bởi 2 cách: Dùng
Softmax_Loss_CCE activation và dùng Loss + Softmax_activation'''

# Test the combined backward and compare with the result obtained when applying 2 functions separately
import numpy as np
import Library.Lib_Activation as activation # type: ignore
import Library.Lib_Loss as loss_CE # CE: Categorical Entropy
# Given softmax_outputs and class_targets
softmax_outputs = np.array([[0.7, 0.1, 0.2],
                            [0.1, 0.5, 0.4],
                            [0.02, 0.9, 0.08]])
class_targets = np.array([0, 1, 1])

# Method 1: Use the combined function
softmax_loss = activation.Activation_Softmax_Loss_CategoricalCrossEntropy()
softmax_loss.backward(softmax_outputs, class_targets)
dvalues1 = softmax_loss.dinputs

# Method 2: Use 2 functions Activation and Loss separately
activation_function = activation.Activation_SoftMax()
activation_function.output = softmax_outputs
loss = loss_CE.Loss_CategoricalCrossentropy()
loss.backward(softmax_outputs, class_targets)
activation_function.backward(loss.dinputs)
dvalues2 = activation_function.dinputs

# Compare the results
print("Gradients obtained by combining loss and activation (Softmax_LossCCE):")
print("dvalues:")
print(dvalues1)
print("Gradients obtained by applying separately loss and activation (Softmax - then -LossCEE):")
print("dvalues:")
print(dvalues2)
print("")
print("Both method give similar results !!!")