'''Viết chương trình python cho phép sử dụng thuật toán cây quyết định (Decision Tree) để
phân loại 2 cụm đám mây điểm 2D như hình bên dưới.'''

import numpy as np
import matplotlib.pyplot as plt
import Library.Lib_Points as point # type:ignore
# Function to compute the Gini index (impurity measure)
def gini_index(y):
    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return 1 - np.sum(probabilities ** 2)

# Function to split the dataset based on a feature and a threshold
def split_data(X, y, feature_index, threshold):
    left_mask = X[:, feature_index] <= threshold
    right_mask = ~left_mask
    X_left, y_left = X[left_mask], y[left_mask]
    X_right, y_right = X[right_mask], y[right_mask]
    return X_left, y_left, X_right, y_right

# Function to find the best split (feature and threshold) that minimizes Giniimpurity
def best_split(X, y):
    best_gini = float('inf')
    best_feature = None
    best_threshold = None
    X_features = X.shape[1]
    for feature_index in range(X_features):
        thresholds = np.unique(X[:, feature_index])
        for threshold in thresholds:
            X_left, y_left, X_right, y_right = split_data(X, y, feature_index, threshold)
            if len(y_left) > 0 and len(y_right) > 0:
                gini_left = gini_index(y_left)
                gini_right = gini_index(y_right)
                weighted_gini = (len(y_left) / len(y)) * gini_left + (len(y_right) / len(y)) * gini_right
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_index
                    best_threshold = threshold
    return best_feature, best_threshold

# Decision Tree node class
class DecisionTreeNode:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value # For leaf nodes, store the class label

# Recursive function to build the decision tree
def build_tree(X, y, max_depth=None, min_samples_split=2, depth=0):
    # Stop splitting if we reach max depth or we have a small number of samples
    if len(np.unique(y)) == 1 or len(y) < min_samples_split or (max_depth and depth >= max_depth):
        return DecisionTreeNode(value=np.unique(y)[0]) # Leaf node
    feature_index, threshold = best_split(X, y)
    if feature_index is None:
        return DecisionTreeNode(value=np.unique(y)[0]) # If no split is possible, return aleaf node
    X_left, y_left, X_right, y_right = split_data(X, y, feature_index, threshold)
    left_node = build_tree(X_left, y_left, max_depth, min_samples_split, depth + 1)
    right_node = build_tree(X_right, y_right, max_depth, min_samples_split, depth + 1)
    return DecisionTreeNode(feature_index, threshold, left_node, right_node)

# Function to predict a single data point
def predict_node(node, x):
    if node.value is not None: # Leaf node
        return node.value
    if x[node.feature_index] <= node.threshold:
        return predict_node(node.left, x)
    else:
        return predict_node(node.right, x)
# Function to predict labels for multiple data points
def predict(tree, X):
    return np.array([predict_node(tree, x) for x in X])
#############################################################################
# Generate Training Data
n_generated_points = 1000
n_classes = 2
dimension = 2
N_total = n_generated_points*n_classes
Generated_Data = point.Circle(n_generated_points,n_classes,dimension)
Data = np.zeros((N_total,2))
Label = np.zeros(N_total)
for i in range(N_total):
    Data[i,0] = Generated_Data.P[i,0]
    Data[i,1] = Generated_Data.P[i,1]
    Label[i] = Generated_Data.L[i]
X_train = Data
y_train = Label
###########################################################################
# Build the decision tree
tree = build_tree(X_train, y_train, max_depth = 15)
##############################################################
################### Generate Test Data #######################
##############################################################
N_total = n_generated_points*n_classes
Generated_Data1 = point.Circle(n_generated_points,n_classes,dimension)
Test_Data = np.zeros((N_total,2))
Test_Label = np.zeros(N_total)
for i in range(N_total):
    Test_Data[i,0] = Generated_Data1.P[i,0]
    Test_Data[i,1] = Generated_Data1.P[i,1]
    Test_Label[i] = Generated_Data1.L[i]
X_test = Test_Data
y_test = Test_Label
#############################################################
# Print accuracy for train data
y_pred = predict(tree, X_train)
# Calculate accuracy
accuracy = np.mean(y_pred == y_train)
print(f'Training Accuracy (Training Data): {accuracy * 100:.2f}%')
############################################################
# Predict on the test data
y_pred = predict(tree, X_test)
# Calculate accuracy
accuracy = np.mean(y_pred == y_test)
print(f'Accuracy (Testing Data): {accuracy * 100:.2f}%')
# Visualize the decision boundary and classification
x_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1
y_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
np.arange(y_min, y_max, 0.01))
# Predict the labels for all points in the meshgrid
grid_points = np.c_[xx.ravel(), yy.ravel()]
Z = predict(tree, grid_points)
Z = Z.reshape(xx.shape)
#################### Plot the original test data ########################
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='coolwarm',
edgecolors='k', marker='o', label='Test Data Points')
# Add labels and title
plt.xlabel('Feature X_test[0]')
plt.ylabel('Feature X_test[1]')
plt.title(f'Test data ({n_classes} Classes)')
plt.show()
##########################################################################
# Plot the decision boundary
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap='coolwarm',
edgecolors='k', marker='o', label='Test Data Points')
# Add labels and title
plt.xlabel('Feature X_test[0]')
plt.ylabel('Feature X_test[1]')
plt.title(f'Decision Tree Classifier - Decision Boundary ({n_classes} Classes)')
plt.legend(loc='best')
plt.show()