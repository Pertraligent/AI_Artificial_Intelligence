import numpy as np
import matplotlib.pyplot as plt
import Library.Lib_Dense as layer # type: ignore
import Library.Lib_Points as point # type: ignore
Traning_Data = point.Spiral(1000,3,2)
Traning_Data.generate
# Visualization of data:
plt.scatter(Traning_Data.P[:, 0], Traning_Data.P[:, 1], c=Traning_Data.L, s=40, cmap=plt.cm.Spectral)
plt.show()
denses1 = layer.Dense(2,3)
denses1.forward(Traning_Data.P)
print("Training data:")
print(Traning_Data.P)
print("\nLabels:")
print(Traning_Data.L)
print("\nOutput of the 1st feedforward:")
print(denses1.output[0:100])