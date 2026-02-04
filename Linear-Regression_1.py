#Linear regression tries to learn a straight-line relationship between inputs and output.
#The goal is simple: find the best weights and bias that minimize error.

import numpy as np
import matplotlib.pyplot as plt

x=np.array([1,2,3,4,5])
y=np.array([3,4,2,4,5])

m=0
c=0
lr=0.01#learning rate
epochs=1000

n=len(x)

for i in range(epochs):
    y_pred=m*x+c

    D_m = (-2/n) * sum(x * (y - y_pred))   # derivative wrt m
    D_c = (-2/n) * sum(y - y_pred)         # derivative wrt c

    m = m - lr * D_m
    c = c - lr * D_c

print("Slope:", m)
print("Intercept:", c)

plt.scatter(x, y)
plt.plot(x, m*x + c)
plt.show()
#Linear regression is a supervised learning algorithm used to model the relationship between input variables and an output variable by fitting a straight-line equation to the data.




