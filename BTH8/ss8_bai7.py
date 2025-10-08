'''Load and test'''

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
Generated_Data_test = point.Spiral(n_generated_points, n_classes, dimension)
X_test = np.array(Generated_Data_test.P)
y_test = np.array(Generated_Data_test.L).astype(int)
# -------------------- Train Random Forest -------------------
#n_trees = 30
#max_depth = 15
#max_features = 1 # Random subspace (like sqrt(features) for classification)
##################### Load model ################################
print("Loading Forest ...")

script_dir = os.path.dirname(os.path.abspath(__file__))
file_name = os.path.join(script_dir, "random_forest_model.pkl")
forest = model.load_model(file_name)
#################### Result with test data #####################
y_pred = rf.predict_forest(X_test, forest)
print(y_pred)
accuracy = np.mean(y_pred == y_test)
print(f'Random Forest Accuracy for Test data: {accuracy * 100:.2f}%')
plt.figure(figsize=(8, 6))
plt.subplot(1, 2, 1) # First subplot
rf.Visualize(X_test,y_test,forest)
plt.subplot(1, 2, 2) # First subplot
rf.Visualize(X_test,y_pred,forest)
plt.show()