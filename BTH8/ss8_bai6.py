'''Train and save'''

import numpy as np
import matplotlib.pyplot as plt
import Library.Lib_RF as rf
import Library.Lib_Points as point
import Library.Lib_RF_Model as model
import os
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
max_depth = 15
max_features = 2 # Random subspace (like sqrt(features) for classification)
print("Building Forest ...")
#forest = rf.build_forest(X_train, y_train, n_trees=n_trees, max_depth=max_depth,max_features=max_features)
forest = model.train_random_forest(X_train, y_train, n_trees=n_trees,
max_depth=max_depth, max_features=max_features)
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
#################### Save Model #############################

base_dir = os.path.dirname(os.path.abspath(__file__))  # thư mục AI
file_name = os.path.join(base_dir, "random_forest_model.pkl")
model.save_model(forest,file_name)