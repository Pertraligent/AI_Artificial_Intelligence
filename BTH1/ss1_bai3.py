''' Viết chương trình tạo ngẫu nhiên n nhóm các điểm có dạng đám mây điểm ở những vị trí
khác nhau trong không gian 2D và 3D.'''

import numpy as np
import matplotlib.pyplot as plt
import math
#generating a randomized data
N = 1000 # number of points per class
D = 2 # dimension
K = 3 # number of classes
P = np.zeros((N*K,D)) # data matrix (each row = single example)
L = np.zeros(N*K, dtype='uint8') # class labels
pi = 3.1415
for j in range(K):
    theta = j*(2*pi)/K
    a = np.cos(theta)
    b = np.sin(theta)
    ix = range(N*j,N*(j+1))
    r = np.zeros(N)
    for i in range(len(r)):
        r[i] = np.random.randn(1)*0.5
    t = np.linspace(0,2*3.1415,N) + np.random.randn(N)*0.2 # theta
    P[ix] = np.c_[a + r*np.sin(t), b + r*np.cos(t)]
    L[ix] = j
# lets visualize the data:
plt.scatter(P[:, 0], P[:, 1], c=L, s=5, cmap=plt.cm.Spectral)
#plt.scatter(P[:, 0], P[:, 1], c=np.zeros(N*K, dtype='uint8'), s=5,cmap=plt.cm.Spectral)
plt.show()