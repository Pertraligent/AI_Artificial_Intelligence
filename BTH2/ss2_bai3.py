'''Viết  chương  trình  Python  cho  phép  thực  hiện  thuật  toán  hồi  quy  tuyến  tính  (linear 
regression) trên 1 tập hợp điểm. '''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import Library.Lib_Points as point

N=100
# study_time = np.zeros(N) # data matrix (each row = single example)
# score = np.zeros(N) # data matrix (each row = single example)
study_time = 0
score = 0
a = 5*np.random.randn(1)
b = 50*np.random.randn(1)
VarX = 0.5
VarY = 50

Training_Data = point.Line(N,1,2)

study_time = Training_Data.P[:,0]
score = Training_Data.P[:,1] + np.random.randn(N)

plt.scatter(study_time[:], score[:], c='blue', s=5, cmap=plt.cm.Spectral)
plt.show()


# for i in range(N):
#     #x[i] = i + VarX*np.random.randn(1)
#     study_time[i] = i
#     score[i] = a*study_time[i] + b + VarY*np.random.randn(1)
# plt.scatter(study_time[:], score[:], c='blue', s=5, cmap=plt.cm.Spectral)
# plt.show()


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
LR = 0.000003
epochs = 200

for i in range(epochs):
    if (i%20 ==0):
        loss_val = loss(a,b,study_time,score)
        print(f'epochs: {i}' + f', loss: {loss_val:.2f}')
        plt.scatter(study_time,score, c='blue', s=5, cmap=plt.cm.Spectral)
        plt.plot(a*study_time+b, c= 'red')
        plt.show()
    a, b = gradient_descent(a,b,study_time,score,LR)
    
print(f'The estimated line equation is: y = {a:.2f}x + ' + f'{b:.2f}')

# Plot the result
plt.scatter(study_time,score, c='blue', s=5, cmap=plt.cm.Spectral)
plt.plot(study_time,a*study_time+b, c= 'red')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
# Add a title to the plot
plt.title('Linear regression')
plt.show()