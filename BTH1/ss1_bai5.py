# Example of Generating Training points
import numpy as np
import Lib_Points as point # type: ignore
import matplotlib.pyplot as plt

n_points = 500
centers = [[0,0,0],[10,10,10],[20,20,5]]

Training_Data = point.Curve(n_points,1,2)

# Visualization of data (2D):
plt.figure(1)
plt.scatter(Training_Data.P[:, 0], Training_Data.P[:, 1], c=Training_Data.L, s=20, cmap=plt.cm.Spectral)
plt.title("Training data")
plt.show()