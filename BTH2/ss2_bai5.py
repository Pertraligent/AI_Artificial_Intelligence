'''Viết  chương  trình  Python  cho  phép  thực  hiện  thuật  toán  hồi  đa  thức  bậc  2  (2nd  order 
polynomial regression - quadratic regression) trên 1 tập hợp điểm.'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

N=1000

study_time = np.zeros((N)) # data matrix (each row = single example)
score = np.zeros((N)) # data matrix (each row = single example)

a = 5*np.random.randn(1)
b = 5*np.random.randn(1)
c = 5*np.random.randn(1)

VarX = 0.5
VarY = 40

study_time = np.linspace(-15, 15, N)

for i in range(N):
    score[i] = a*(study_time[i]**2) + b*study_time[i] + c + VarY*np.random.randn(1)

plt.scatter(study_time[:], score[:], c='blue', s=5, cmap=plt.cm.Spectral)
plt.show()

def loss(a,b,c,X,Y): # MSE Loss
    total_error = 0
    for i in range(len(X)):
        total_error += (Y[i] - (a*(X[i]**2) + b*X[i] + c))**2
    total_error = total_error / float(len(X))
    return total_error

def gradient_descent(a_now, b_now, c_now, X, Y, LR):
    a_gradient = 0
    b_gradient = 0
    c_gradient = 0
    n = len(X)
    for i in range(n):
        a_gradient += -(2/n) * (X[i]**2) * (Y[i] - (a_now * (X[i]**2) + b_now * X[i] + c_now))
        b_gradient += -(2/n) * X[i] * (Y[i] - (a_now * (X[i]**2) + b_now * X[i] + c_now))
        c_gradient += -(2/n) * (Y[i] - (a_now * (X[i]**2) + b_now * X[i] + c_now))
    a = a_now - a_gradient*LR
    b = b_now - b_gradient*LR
    c = c_now - c_gradient*LR
    return a,b,c

# Run the algorithm
a = 0
b = 0
c = 0
LR = 0.00005
epochs = 1000

for i in range(epochs):
    if (i%50 ==0):
        loss_val = loss(a,b,c,study_time,score)
        print(f'epochs: {i}' + f', loss: {loss_val:.2f}')
        plt.scatter(study_time,score, c='blue', s=5, cmap=plt.cm.Spectral)
        plt.plot(study_time, a*study_time**2 + b*study_time + c, c= 'red')
        plt.show()
    a, b, c = gradient_descent(a,b,c,study_time,score,LR)

print(f'The estimated line equation is: y = {a:.2f}x^2 + ' + f'{b:.2f}x +' + f'{c:.2f}')

# Plot the result
plt.scatter(study_time,score, c='blue', s=5, cmap=plt.cm.Spectral)
plt.plot(study_time, a*study_time**2 + b*study_time + c, c= 'red')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
# Add a title to the plot
plt.title('Parabol regression')
plt.show()