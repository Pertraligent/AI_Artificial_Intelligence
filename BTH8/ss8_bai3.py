'''Tổng quát hóa chương trình python sử dụng thuật toán cây quyết định (Decision Tree) đã
viết ở bài 2 để viết chương trình phân loại các kiểu dữ liệu điểm 2D khác nhau, với số lượng lớp
(classes) tùy ý. Hinh2h bên dưới là kết quả phân loại 3 classes khác nhau của dữ liệu điểm theo
hình xoắn ốc.'''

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
            X_left, y_left, X_right, y_right = split_data(X, y, feature_index,
            threshold)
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
        return DecisionTreeNode(value=np.unique(y)[0]) # If no split is possible, return a leaf node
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

# Function to generate synthetic data
def generate_synthetic_data(n_points, n_classes, n_features):
    means = np.random.uniform(-10, 10, (n_classes, n_features))
    covs = np.array([np.eye(n_features) for _ in range(n_classes)]) # Identity covariance matrix
    points = []
    labels = []
    for i in range(n_classes):
        class_points = np.random.multivariate_normal(means[i], covs[i], n_points)
        points.append(class_points)
        labels.append(np.full(n_points, i))
    X = np.vstack(points)
    y = np.hstack(labels)
    return X, y
#############################################################################
# Generate Training Data
n_generated_points = 1000
n_classes = 3
dimension = 2
N_total = n_generated_points*n_classes
Generated_Data = point.Spiral(n_generated_points,n_classes,dimension)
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
tree = build_tree(X_train, y_train, max_depth=18)
#############################################################
# Predict on the Training data
y_pred = predict(tree, X_train)
# Calculate accuracy
accuracy = np.mean(y_pred == y_train)
print(f'Training Accuracy: {accuracy * 100:.2f}%')
# Visualize the decision boundary and classification
x_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1
y_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
# Predict the labels for all points in the meshgrid
grid_points = np.c_[xx.ravel(), yy.ravel()]
Z = predict(tree, grid_points)
Z = Z.reshape(xx.shape)
#########################################################################
#################### Plot the original test data #######################
plt.subplot(1, 2, 1) # First subplot
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='coolwarm',
edgecolors='k', marker='o', label='Training Data Points')
# Add labels and title
plt.xlabel('Feature X_test[0]')
plt.ylabel('Feature X_test[1]')
plt.title(f'Training data ({n_classes} Classes)')
plt.axis([-1.1, 1.1, -1.1, 1.1])
#plt.show()
#########################################################################
plt.subplot(1, 2, 2) # Second subplot
# Plot the decision boundary
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_pred, cmap='coolwarm',
edgecolors='k', marker='o')
# Add labels and title
plt.xlabel('Feature X_test[0]')
plt.ylabel('Feature X_test[1]')
plt.title(f'Decision Tree Classifier - Decision Boundary ({n_classes} Classes)')
plt.axis([-1.1, 1.1, -1.1, 1.1])
plt.legend(loc='best')
plt.show()
############################### Test Data ###############################
print("Now build a test data to test the decision tree")
#############################################################################
# Generate Test Data
n_generated_points = 1000
n_classes = 3
dimension = 2
N_total = n_generated_points*n_classes
Test_Data = point.Spiral(n_generated_points,n_classes,dimension)
Data = np.zeros((N_total,2))
Label = np.zeros(N_total)
for i in range(N_total):
    Data[i,0] = Test_Data.P[i,0]
    Data[i,1] = Test_Data.P[i,1]
    Label[i] = Test_Data.L[i]
X_test= Data
y_test = Label
# Predict on the test data
y_pred = predict(tree, X_test)
# Calculate accuracy
accuracy = np.mean(y_pred == y_test)
print(f'Test Accuracy: {accuracy * 100:.2f}%')
# Visualize the decision boundary and classification
x_min, x_max = X_test[:, 0].min() - 1, X_test[:, 0].max() + 1
y_min, y_max = X_test[:, 1].min() - 1, X_test[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
# Predict the labels for all points in the meshgrid
grid_points = np.c_[xx.ravel(), yy.ravel()]
Z = predict(tree, grid_points)
Z = Z.reshape(xx.shape)
# --------------- PLOT the Test -------------------------#
plt.subplot(1, 2, 1) # First subplot
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='coolwarm',
edgecolors='k', marker='o', label='Training Data Points')
# Add labels and title
plt.xlabel('Feature X_test[0]')
plt.ylabel('Feature X_test[1]')
plt.title(f'Test data ({n_classes} Classes)')
plt.axis([-1.1, 1.1, -1.1, 1.1])
#plt.show()
plt.subplot(1, 2, 2) # Second subplot
# Plot the decision boundary
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap='coolwarm',
edgecolors='k', marker='o')
# Add labels and title
plt.xlabel('Feature X_test[0]')
plt.ylabel('Feature X_test[1]')
plt.title(f'Prediction with Test Data - Decision Boundary ({n_classes} Classes)')
plt.axis([-1.1, 1.1, -1.1, 1.1])
plt.legend(loc='best')
plt.show()