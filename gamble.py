import numpy as np
import matplotlib
# matplotlib.use(u'MacOSX')
import matplotlib.pyplot as plt
import random


def spin(bet):
    weight = [4.0 / 3, 1, 0]
    choice = random.choice([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2,
    ])
    return int(weight[choice] * bet[choice])


def compute(low_value, num_iterations=1000):
    cash = 200
    xs = []
    ys = []
    for x in range(num_iterations):
        cut = int(cash / 2)
        cash -= cut

        low_bet = int(cut * low_value)
        high_bet = cut - low_bet
        bet = [low_bet, high_bet, 0]
        winnings = spin(bet)
        print(f'cash {cash}, cut {cut}, bet {bet}, winnings {winnings}')
        cash += winnings

        xs.append(x)
        ys.append(cash)
        if cash == 1:
            break
    return xs, ys


##############################
x_data, y_data = compute(2.0 / 3.0, num_iterations=20)
fig, ax = plt.subplots()
ax.plot(x_data, y_data)
plt.show()
#exit(0)
##############################
x_scatter = []
y_scatter = []
for i in range(5000):
    low = random.random()
    x_data, y_data = compute(low)
    x_scatter.append(low)
    y_scatter.append(y_data[-1])
fig, ax = plt.subplots()
ax.scatter(x_scatter, y_scatter, alpha=0.05)
plt.show()
