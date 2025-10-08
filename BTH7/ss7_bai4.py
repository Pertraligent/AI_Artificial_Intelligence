'''Example train code'''

import Library.Lib_MNIST as dataset # type: ignore
import numpy as np
import Library.Lib_Activation as activation # type: ignore
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Optimizer as optimization # type: ignore
import matplotlib.pyplot as plt
import Library.Lib_Model as NNModel # type: ignore
import Library.Lib_Loss as loss_function
import Library.Lib_Accuracy as accuracy # type: ignore
import os
import cv2
print("Loading the dataset ...")
X, y, X_test, y_test = dataset.create_data_MNIST("D:\Documents\AI\Fashion_Mnist_Images")
print("Dataset Loaded !")
############################################################################################
############################# Scale the data to [-1;1] #####################################
############################################################################################
X = dataset.scale(X,-1,1)
X_test = dataset.scale(X_test,-1,1)
####################################################################################################
######################################## Data flattening ###########################################
############################ Reshape all the images to 1D vectors ##################################
####################################################################################################
X = X.reshape((X.shape[0],-1))
X_test = X_test.reshape((X_test.shape[0],-1))
####################################################################################################
###################################### Data shuffling ##############################################
####################################################################################################
# Create keys to allow shuffling 2 vectors X and y simultaneously
keys = np.array(range(X.shape[0]))
np.random.shuffle(keys)
# Now shuffle the training data
X = X[keys]
y = y[keys]
print("X shape:")
print(X.shape)
print("y shape:")
print(y.shape)
# Create keys to allow shuffling 2 vectors X and y simultaneously
keys = np.array(range(X_test.shape[0]))
np.random.shuffle(keys)
# Now shuffle the test data
X_test = X_test[keys]
y_test = y_test[keys]
####################################################################################################
###################################### Training now ################################################
####################################################################################################
#################################### Test the NN now ###############################################
model = NNModel.Model()
model.add(layer.Layer_Dense_Regularization(X.shape[1],128))
model.add(activation.Activation_ReLU())
#model.add(layer.Dense_Dropout(0.1))
model.add(layer.Layer_Dense_Regularization(128,128))
model.add(activation.Activation_ReLU())
model.add(layer.Layer_Dense_Regularization(128,10))
model.add(activation.Activation_Linear())
model.set(
loss = activation.Activation_Softmax_Loss_CategoricalCrossEntropy(),
optimizer = optimization.Optimizer_Adam(learning_rate = 0.01, decay = 1e-4),
accuracy = accuracy.Accuracy_Categorical()
)
model.finalize()
#model.train(X, y, validation_data = (X_test, y_test), epochs = 10, batch_size =32,print_every = 100)
validation_data = (X_test, y_test)
print("X_validation shape:")
print(validation_data[0].shape)
print("y_validation shape:")
print(validation_data[0].shape)
print("")
print("NOW START TRAINING ...")
print("")
model.train(X, y, epochs = 100, print_every = 1, validation_data = validation_data)
################### Save Model ####################
parameters = model.get_parameters()
print("Saving model ...")
model.save_parameters('D:\Documents\AI\Fashion_Mnist_Images\MNIST_fashion.parms')
print("Model saved !")
##################################### TEST NOW ##########################################