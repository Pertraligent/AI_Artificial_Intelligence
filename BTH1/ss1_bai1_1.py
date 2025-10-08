'''Viết chương trình tạo ngẫu nhiên n nhóm các điểm có dạng đường thẳng ở những vị trí
khác nhau trong không gian 2D'''

# Line dataset
import numpy as np
import matplotlib.pyplot as plt
import math
#generating a randomized data
N = 100 # number of points per class
D = 2 # dimension
K = 6 # number of classes
P = np.zeros((N*K,D)) # data matrix (each row = single example)
L = np.zeros(N*K, dtype='uint8') # class labels
STT = 1
count = 1
for j in range(K):
    if math.fmod(K,2) == 1:
        if j==0:
            a = 0
        else:
            a = STT*((-1)**(count))
            count+=1
            if count==3:
                count=1
                STT+=1
    else:
        a = STT*((-1)**(count))
        count+=1
        if count==3:
            count=1
            STT+=1
    b = np.zeros(N)
    for i in range(len(b)):
        b[i] = np.random.randn(1)
    ix = range(N*j,N*(j+1))
    t = np.linspace(-10,10,N)
    if (D == 2):
        P[ix] = np.c_[t, a*t + b]
        L[ix] = j
# lets visualize the data:
plt.scatter(P[:, 0], P[:, 1], c=L, s=20, cmap=plt.cm.Spectral)
plt.show()