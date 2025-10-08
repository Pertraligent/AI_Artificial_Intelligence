''' Viết chương trình tính hàm loss từ softmax output theo công thức categorical cross-entropy'''

import numpy as np
import Library.Lib_Loss as loss # type: ignore

softmax_output = np.array([[7, 0.1, 0.2, 3],
                           [0.1, 6, 0.4, 5],
                           [0.02, 0.8, 0.9, 2]])
#class_target = np.array([0, 1, 1]) # cat, dog, dog
class_target = np.array([[1, 0, 0, 0],
                         [0, 1, 0, 0],
                         [0, 0, 1, 0]])

loss_function = loss.CategoricalCrossentropy()
loss = loss_function.calculate(softmax_output,class_target)
print(loss)

predictions = np.argmax(softmax_output, axis = 1)
print(predictions)

if (len(class_target.shape) == 2):
    class_target = np.argmax(class_target,axis=1)

# Calculate the accuracy (True = 1, False = 0)
accuracy = np.mean(predictions == class_target)
print("Accuracy: ", accuracy)