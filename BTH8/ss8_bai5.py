'''Viết chương trình thực hiện cho phép thực hiệ Linear Regression và Quadratic Regression
sử dụng Regression Tree.'''


import Library.Lib_MNIST as dataset # type: ignore
import numpy as np
import Library.Lib_Points as point # type: ignore
import matplotlib.pyplot as plt
import Library.Lib_RF as rf # type: ignore
X, y, X_test, y_test = dataset.create_data_MNIST("./MNIST_digit_dataset")
############################################################################################
############################# Scale the data to [-1;1] #####################################
############################################################################################
X = dataset.scale(X,-1,1)
X_test = dataset.scale(X_test,-1,1)
####################################################################################################
######################################## Data flattening###########################################
############################ Reshape all the images to 1D vectors##################################
####################################################################################################
X = X.reshape((X.shape[0],-1))
X_test = X_test.reshape((X_test.shape[0],-1))
####################################################################################################
###################################### Data shuffling##############################################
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
###################################### Training now################################################
####################################################################################################
############################################ Test the NN now
#######################################
# -------------------- Train Random Forest -------------------
n_trees = 12
max_depth = 15
max_features = 3 # Random subspace (like sqrt(features) for classification)
validation_data = (X_test, y_test)
print("X_validation shape:")
print(validation_data[0].shape)
print("y_validation shape:")
print(validation_data[0].shape)
print("")
print("NOW START TRAINING ...")
print("")
forest = rf.build_forest(X, y, n_trees=n_trees, max_depth=max_depth,
max_features=max_features)
########################## Predict on test dataset#############################
y_pred = rf.predict_forest(X_test, forest)
accuracy = np.mean(y_pred == y_test)
print(f'Random Forest Accuracy: {accuracy * 100:.2f}%')