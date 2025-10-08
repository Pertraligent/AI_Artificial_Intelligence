# # Line dataset
# import numpy as np
# import matplotlib.pyplot as plt
# import math
# #generating a randomized data
# N = 1000 # number of points per class
# D = 2 # dimension
# K = 5 # number of classes
# P = np.zeros((N*K,D)) # data matrix (each row = single example)
# L = np.zeros(N*K, dtype='uint8') # class labels
# STT = 1
# count = 1
# for j in range(K):
#     ix = range(N*j,N*(j+1))
#     r = np.zeros(N)
#     for i in range(len(r)):
#         r = np.linspace(0.0, 10.0, N) + np.random.randn(N) * 0.5
#     theta = np.linspace(0, 2*3.1415, N) #+ np.random.randn(N)*0.2 # theta
#     P[ix] = np.c_[r*np.cos(theta + (2*j*np.pi/K)), r*np.sin(theta + (2*j*np.pi/K))]
#     L[ix] = j
#     r += 1
# # lets visualize the data:
# plt.scatter(P[:, 0], P[:, 1], c=L, s=5, cmap=plt.cm.Spectral)
# plt.show()
'''
Viết một Class Points trong đó cho phép định nghĩa các dataset xoắn ốc, tròn, thẳng và đám
mây điểm ở những vị trí khác nhau trong không gian (2D, 3D).
'''
import numpy as np
import matplotlib.pyplot as plt
import math
#generating a randomized data
N = 1000 # number of points per class
D = 2 # dimension
K = 3 # number of classes
P = np.zeros((N*K,D)) # data matrix (each row = single example)
L = np.zeros(N*K, dtype='uint8') # class labels
for j in range(K):
    ix = range(N*j,N*(j+1))
    r = np.linspace(0.0,1,N) # radius
    t = np.linspace(j*4,(j+1)*4,N) + np.random.randn(N)*0.5 # theta
    P[ix] = np.c_[r*np.sin(t), r*np.cos(t)]
    L[ix] = j
# lets visualize the data:
plt.scatter(P[:, 0], P[:, 1], c=L, s=10, cmap=plt.cm.Spectral)
plt.show()