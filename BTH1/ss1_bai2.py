'''Viết chương trình tạo ngẫu nhiên n nhóm các điểm có dạng hình tròn.'''

import numpy as np
import matplotlib.pyplot as plt
import math
#generating a randomized data
N = 1000 # number of points per class
D = 2 # dimension
K = 3 # number of classes
P = np.zeros((N*K,D)) # data matrix (each row = single example)
L = np.zeros(N*K, dtype='uint8') # class labels
STT = 1
count = 1
for j in range(K):
    ix = range(N*j,N*(j+1))
    r = np.zeros(N)
    for i in range(len(r)):
        r[i] = (j+1)*3 + np.random.randn(1)*1
    theta = np.linspace(0,2*3.1415,N)  #np.random.randn(N)*0.2 # theta
    P[ix] = np.c_[r*np.cos(theta), r*np.sin(theta)]
    L[ix] = j
# lets visualize the data:
plt.scatter(P[:, 0], P[:, 1], c=L, s=5, cmap=plt.cm.Spectral)
plt.show()
