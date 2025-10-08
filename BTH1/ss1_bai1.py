'''Viết chương trình tạo ngẫu nhiên n nhóm các điểm có dạng đường thẳng ở những vị trí
khác nhau trong không gian 2D'''

import numpy as np
import matplotlib.pyplot as plt
#generating a randomized data
N = 100 # number of points per class
D = 2 # dimension
K = 1 # number of classes
P = np.zeros((N*K,D)) # data matrix (each row = single example)
L = np.zeros(N*K, dtype='uint8') # class labels
for j in range(K):
    a = 2* (j - 8)
    b = np.zeros(N)
    for i in range(len(b)):
        b[i] = (j-100)*3 + np.random.randn(1)*1
    ix = range(N*j,N*(j+1))
    t = np.linspace(0,N,N)
    P[ix] = np.c_[t, (a*t + b) + np.random.randn(1)*1]
    L[ix] = j
# lets visualize the data:
plt.scatter(P[:, 0], P[:, 1], c=L, s=40, cmap=plt.cm.Spectral)
plt.show()

