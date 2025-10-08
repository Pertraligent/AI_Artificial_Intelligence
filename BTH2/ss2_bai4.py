'''Viết  chương  trình  Python  cho  phép  đọc file csv và thực  hiện  thuật  toán  hồi  quy  tuyến  tính  (linear 
regression) trên 1 tập hợp điểm. '''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import Library.Lib_Points as point
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
input_folder = os.path.join(script_dir, "points_line1.csv")

data = pd.read_csv(input_folder)

print(data.head())
studytime = data['studytime'].to_numpy() # Convert to NumPy array
score = data['score'].to_numpy() # Convert to NumPy array
print(studytime)
print(score)

def loss(a,b,X,Y): # MSE Loss
    total_error = 0
    for i in range(len(X)):
        total_error += (Y[i] - (a*X[i]+b))**2
    total_error = total_error / float(len(X))
    return total_error

def gradient_descent(a_now, b_now, X, Y, LR):
    a_gradient = 0
    b_gradient = 0
    n = len(X)
    for i in range(n):
        a_gradient += -(2/n) * X[i] * (Y[i] - (a_now * X[i] + b_now))
        b_gradient += -(2/n) * (Y[i] - (a_now * X[i] + b_now))
    a = a_now - a_gradient*LR
    b = b_now - b_gradient*LR
    return a,b
# Run the algorithm
a = 0
b = 0
LR = 0.00003
epochs = 2000
for i in range(epochs):
    if (i%100 ==0):
        loss_val = loss(a,b,studytime,score)
        print(f'epochs: {i}' + f', loss: {loss_val:.2f}')
        plt.scatter(studytime,score, c='blue', s=5, cmap=plt.cm.Spectral)
        plt.plot(a*studytime+b, c= 'red')
        plt.show()
    a, b = gradient_descent(a,b,studytime,score,LR)
print(f'The estimated line equation is: y = {a:.3f}x + ' + f'{b:.3f}')
# Plot the result
plt.scatter(studytime,score, c='blue', s=5, cmap=plt.cm.Spectral)
plt.plot(a*studytime+b)
plt.show()