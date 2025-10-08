import numpy as np 
import matplotlib.pyplot as plt 
 
#generating a randomized data 
N = 100 # number of points per class 
D = 2 # dimensionality 
K = 3 # number of classes 
 
P = np.zeros((N*K,D)) # data matrix (each row = single example) 
L = np.zeros(N*K, dtype='uint8') # class labels 
for j in range(K): 
  ix = range(N*j,N*(j+1)) 
  r = np.linspace(0.0,1,N) # radius 
  t = np.linspace(j*4,(j+1)*4,N)  + np.random.randn(N)*0.2 # theta 
  P[ix] = np.c_[r*np.sin(t), r*np.cos(t)] 
  L[ix] = j 
 
# lets visualize the data: 
plt.scatter(P[:, 0], P[:, 1], c=L, s=40, cmap=plt.cm.Spectral) 
plt.show()