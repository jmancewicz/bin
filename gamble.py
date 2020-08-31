import numpy as np
import matplotlib
# matplotlib.use(u'MacOSX')
import matplotlib.pyplot as plt
import random


def spin(bet):
    """
    Function to simulate a spin.
    Randomly select from 0, 1, and 2.
    Return the percentage weight times the bet for that choice.
    :param bet:
    :return: winnings
    """
    weight = [2, 3, 5, 10, 20]
    number = [12, 6, 4, 2, 1]

    total = sum(number)
    for w, n in zip(weight, number):
        print(w, n, total, w * n / total)
    exit(0)

    # Use double list comprehension to make choices
    choices = [x for i, n in enumerate(number) for x in [i] * n]
    choice = random.choice(choices)

    winnings = int(weight[choice] * bet[choice]), choice
    return winnings


def compute(low_value, num_iterations=1000):
    """
    Function to simulate a betting session.
    Start with a fixed amount of cash.
    Cut that in half. Hold onto have and divide the cut into bets on the spin.
    repeat num_iterations times or until the cut is 0
    :param low_value:
    :param num_iterations:
    :return: xs and ys: history of the betting
    """
    cash = 200
    xs = []
    ys = []
    for x in range(num_iterations):
        cut = int(cash / 2)
        if cut == 0:
            break
        if cash > 400:
            break

        low_bet = int(cut * low_value)
        high_bet = cut - low_bet
        bet = [low_bet, high_bet, 0, 0, 0]
        winnings, choice = spin(bet)
        # print(f'cash {cash}, cut {cut}, bet {bet}, choice {choice}, winnings {winnings}')
        cash -= cut
        cash += winnings

        xs.append(x)
        ys.append(cash)

    return xs, ys


def main():
    do_scatter_plots = True
    number_of_plots = 3 if do_scatter_plots else 1

    # Compute an example betting run
    x_data, y_data = compute(2.0 / 3.0, num_iterations=200)

    plt.figure(figsize=(7.5, 10))
    plt.subplot(number_of_plots, 1, 1)
    plt.plot(x_data, y_data)
    plt.title('Example run')
    plt.xlabel('Iterations')
    plt.ylabel('Cash')

    # Do we want to add scatter plots?
    if do_scatter_plots:
        # Set up three arrays for gathering plotting data
        x_scatter = []
        y_scatter = []
        c_scatter = []

        # Run many betting runs to gather scatter data
        number_of_runs = 1000
        for i in range(number_of_runs):
            low_value = random.random()
            x_data, y_data = compute(low_value)
            plt.plot(x_data, y_data)
            x_scatter.append(low_value)
            # Grab the ending cash value
            y_scatter.append(y_data[-1])
            # Grab the length of the cash array which is number of bets made in this run
            c_scatter.append(len(y_data))

        average = sum(y_scatter) / len(y_scatter)
        plt.subplot(number_of_plots, 1, 2)
        # plt.hist(x_scatter, y_scatter, bins=10)
        plt.scatter(x_scatter, y_scatter, alpha=0.05)
        plt.title(f'Ending balance {number_of_runs} runs (average {average})')
        plt.xlabel('Amount on low value')
        plt.ylabel('End Cash')
        plt.plot([0, 1], [average, average])

        plt.subplot(number_of_plots, 1, 3)
        plt.scatter(x_scatter, c_scatter, alpha=0.05)
        plt.title(f'Number of bets {number_of_runs} runs')
        plt.xlabel('Amount on low value')
        plt.ylabel('Iterations')

    plt.show()


main()
