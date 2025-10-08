'''Viết 1 chương trình python sử dụng thuật toán cây quyết định (Decision Tree) cho phép người
dùng nhập vào 4 đặc tính của loài động vật (toothed, hair, breathes, legs) và xác định xem động
vật đó là loài có vú (Mammal) hay bò sát (Reptile).'''

import pandas as pd
import numpy as np
# Create DataFrame
data = pd.DataFrame({
"toothed": ["True", "True", "True", "False", "True", "True", "True", "True",
"True", "False"],
"hair": ["True", "True", "False", "True", "True", "True", "False", "False",
"True", "False"],
"breathes": ["True", "True", "True", "True", "True", "True", "False", "True",
"True", "True"],
"legs": ["True", "True", "False", "True", "True", "True", "False", "False",
"True", "True"],
"species": ["Mammal", "Mammal", "Reptile", "Mammal", "Mammal", "Mammal",
"Reptile", "Reptile", "Mammal", "Reptile"]
}, columns=["toothed", "hair", "breathes", "legs", "species"])
print("Data:")
print(data)
# Convert Boolean columns to integers (True -> 1, False -> 0)
data = data.map(lambda x: 1 if x == 'True' else 0 if x == 'False' else x)
# Split features and target
features = data[["toothed", "hair", "breathes", "legs"]]
target = data["species"]
# Convert target to a list for easier handling
target = target.tolist()
# Utility functions
def gini_impurity(y):
    """Compute the Gini impurity for a set of labels."""
    classes = set(y)
    impurity = 1
    for c in classes:
        prob_of_c = y.count(c) / len(y)
        impurity -= prob_of_c ** 2
    return impurity

def split_data(X, y, feature_index, threshold):
    """Split the data into two sets based on a feature and a threshold."""
    left_X, right_X, left_y, right_y = [], [], [], []
    for i in range(len(X)):
        if X[i][feature_index] <= threshold:
            left_X.append(X[i])
            left_y.append(y[i])
        else:
            right_X.append(X[i])
            right_y.append(y[i])
    return left_X, right_X, left_y, right_y

def best_split(X, y):
    """Find the best feature and threshold to split the data on."""
    best_gini = float('inf')
    best_feature = None
    best_threshold = None
    best_left_X = None
    best_right_X = None
    best_left_y = None
    best_right_y = None
    for feature_index in range(len(X[0])): # Iterate through each feature
        thresholds = set([x[feature_index] for x in X]) # Unique values in this feature
        for threshold in thresholds:
            left_X, right_X, left_y, right_y = split_data(X, y, feature_index, threshold)
            gini = (len(left_y) / len(y)) * gini_impurity(left_y) + (len(right_y) / len(y)) * gini_impurity(right_y)
            if gini < best_gini:
                best_gini = gini
                best_feature = feature_index
                best_threshold = threshold
                best_left_X = left_X
                best_right_X = right_X
                best_left_y = left_y
                best_right_y = right_y
    return best_feature, best_threshold, best_left_X, best_right_X, best_left_y, best_right_y

def build_tree(X, y, depth=0, max_depth=5):
    """Recursively build a decision tree."""
    if len(set(y)) == 1: # If all target values are the same
        return {'label': y[0]}
    if depth >= max_depth: # If max depth is reached
        return {'label': max(set(y), key=y.count)}
    feature, threshold, left_X, right_X, left_y, right_y = best_split(X, y)
    # Build subtrees
    left_tree = build_tree(left_X, left_y, depth + 1, max_depth)
    right_tree = build_tree(right_X, right_y, depth + 1, max_depth)
    return {
    'feature': feature,
    'threshold': threshold,
    'left': left_tree,
    'right': right_tree
    }

def print_tree(tree, feature_names, depth=0):
    """Recursively print the decision tree."""
    if 'label' in tree:
        print(f"{' ' * depth}Predict: {tree['label']}")
    else:
        print(f"{' ' * depth}If {feature_names[tree['feature']]} <= {tree['threshold']}:")
        print_tree(tree['left'], feature_names, depth + 1)
        print(f"{' ' * depth}Else:")
        print_tree(tree['right'], feature_names, depth + 1)

def predict(tree, X):
    """Make a prediction based on a decision tree."""
    if 'label' in tree:
        return tree['label']
    feature_value = X[tree['feature']]
    if feature_value <= tree['threshold']:
        return predict(tree['left'], X)
    else:
        return predict(tree['right'], X)
    
# Convert features to a list for easy handling
X = features.values.tolist()
# Build the decision tree
tree = build_tree(X, target, max_depth=3)
# Print the tree structure
print("\nDecision Tree Structure:")
print_tree(tree, features.columns)
# Predict on the training data
predictions = [predict(tree, x) for x in X]
# Calculate accuracy
accuracy = sum([1 if p == t else 0 for p, t in zip(predictions, target)]) / len(target)
print(f"\nAccuracy: {accuracy:.2f}")

# Function to get user input and predict the species
def get_user_input():
    print("\nPlease enter the following feature values (True/False):")
    toothed = input("Toothed (True/False): ").strip().lower()
    hair = input("Hair (True/False): ").strip().lower()
    breathes = input("Breathes (True/False): ").strip().lower()
    legs = input("Legs (True/False): ").strip().lower()
    # Convert user input to 1 (True) or 0 (False)
    user_input = [1 if x == 'true' else 0 for x in [toothed, hair, breathes, legs]]
    # Make the prediction
    prediction = predict(tree, user_input)
    print(f"Predicted species: {prediction}")
# Ask the user for input and predict
get_user_input()