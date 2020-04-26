import numpy as np
import matplotlib
# matplotlib.use(u'MacOSX')
import matplotlib.pyplot as plt
import random


def compute(low_value, high_value, num_iterations=1000):
    y = 20
    values = [0.5, 2.0 / 3, -1]
    values = [low_value, high_value, -1]
    xs = []
    ys = []
    for x in range(num_iterations):
        choice = random.choice([
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2,
        ])
        dy = values[choice]
        y += dy
        xs.append(x)
        ys.append(y)
        if y < 0:
            break
    return xs, ys


##############################
x_data, y_data = compute(0.5, 0.5)
fig, ax = plt.subplots()
ax.plot(x_data, y_data)
plt.show()

##############################
x_scatter = []
y_scatter = []
for i in range(5000):
    low = random.random()
    high = 1 - low
    x_data, y_data = compute(low, high)
    x_scatter.append(low)
    y_scatter.append(y_data[-1])
fig, ax = plt.subplots()
ax.scatter(x_scatter, y_scatter, alpha=0.05)
plt.show()
