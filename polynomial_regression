import matplotlib.pyplot as plt
import numpy as np
x_origin = np.array([x+np.random.normal(0, 150) for x in range(1000)])
x = x_origin.copy()
# y = np.array([9,6,5,74,67,88,129,162,144,234,255,194,267,392])
polynom_deg = 8
y = 0.01*(x - 200)**polynom_deg + 50 + np.random.normal(0, 20, len(x))
y*=2
x = (x-np.mean(x))/np.std(x)

parameters = [0 for _ in range(polynom_deg+1)]
alpha = 0.001
threshold = 0.01
mse = None
current_mse = None
epoch = 0
while True:
    epoch+=1
    polynoms_arr = []
    for elm in x:
        polynom = 0
        for deg in range(polynom_deg+1):
            polynom += parameters[deg]*(elm**deg)
        polynoms_arr.append(polynom)
    mse = 0
    for i in range(len(x)):
        mse += (polynoms_arr[i]-y[i])**2
    mse /= len(x)
    print(mse)
    for deg in range(polynom_deg+1):
        deriv_loss = 0
        for i in range(len(x)):
            deriv_loss += (x[i]**deg)*(polynoms_arr[i]-y[i])
        deriv_loss /= len(x)
        parameters[deg]-=alpha*deriv_loss
    if current_mse is not None and current_mse<mse:
        print(current_mse,mse)
        break
    if current_mse is not None and abs(current_mse-mse)<threshold:
        print(current_mse,mse)
        break
    current_mse = mse
 
plt.scatter(x_origin,y)
x = np.linspace(np.min(x_origin),np.max(x_origin),1000)
def polyn(x):
    res = 0
    std_x = (x-np.mean(x_origin))/np.std(x_origin)
    for i in range(len(parameters)):
        res += parameters[i]*(std_x**i)
    return res
plt.plot(x,polyn(x),c="r")

plt.show()
