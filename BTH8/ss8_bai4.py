'''Viết chương trình thực hiện yêu cầu giống như BT3, nhưng lần này sử dụng thuật toán
Random Forest (RF). So sánh hiệu suất giữa 2 thuật toán DT (Decision Tree) và RF (Random
Forest). Kết luận.'''

import numpy as np
import matplotlib.pyplot as plt
import Library.Lib_RF as rf
import Library.Lib_Points as point
# -------------------- Generate Data ------------------------
n_generated_points = 1000
n_classes = 3
dimension = 2
N_total = n_generated_points * n_classes
Generated_Data = point.Spiral(n_generated_points, n_classes, dimension)
X_train = np.array(Generated_Data.P)
y_train = np.array(Generated_Data.L).astype(int)
Generated_Data_test = point.Spiral(n_generated_points, n_classes, dimension)
X_test = np.array(Generated_Data_test.P)
y_test = np.array(Generated_Data_test.L).astype(int)

# -------------------- Train Random Forest -------------------
n_trees = 30
max_depth = 17
max_features = 1 # Random subspace (like sqrt(features) for classification)
print("Building Forest ...")
forest = rf.build_forest(X_train, y_train, n_trees=n_trees, max_depth=max_depth,
max_features=max_features)

#################### Result with training data ####################
y_pred = rf.predict_forest(X_train, forest)
accuracy = np.mean(y_pred == y_train)
print(f'Random Forest Accuracy for Training data: {accuracy * 100:.2f}%')
plt.figure(figsize=(8, 6))
plt.subplot(1, 2, 1) # First subplot
rf.Visualize(X_train,y_train,forest)
plt.subplot(1, 2, 2) # First subplot
rf.Visualize(X_train,y_pred,forest)
plt.show()

#################### Result with test data #####################
y_pred = rf.predict_forest(X_test, forest)
accuracy = np.mean(y_pred == y_test)
print(f'Random Forest Accuracy for Test data: {accuracy * 100:.2f}%')
plt.figure(figsize=(8, 6))
plt.subplot(1, 2, 1) # First subplot
rf.Visualize(X_test,y_test,forest)
plt.subplot(1, 2, 2) # First subplot
rf.Visualize(X_test,y_pred,forest)
plt.show()