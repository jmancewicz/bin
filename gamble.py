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
    weight = [4.0 / 3, 1, 0]
    choice = random.choice([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2,
    ])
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
        cash -= cut

        low_bet = int(cut * low_value)
        high_bet = cut - low_bet
        bet = [low_bet, high_bet, 0]
        winnings, choice = spin(bet)
        print(f'cash {cash}, cut {cut}, bet {bet}, choice {choice}, winnings {winnings}')
        cash += winnings

        xs.append(x)
        ys.append(cash)

    return xs, ys


def main():
    do_scatter_plots = True
    number_of_plots = 3 if do_scatter_plots else 1

    # Compute an example betting run
    x_data, y_data = compute(2.0 / 3.0, num_iterations=200)
    fig, ax = plt.subplots(number_of_plots)
    ax[0].plot(x_data, y_data)
    ax[0].set_title('Example run')

    # Do we want to add scatter plots?
    if do_scatter_plots:
        # Set up three arrays for gathering plotting data
        x_scatter = []
        y_scatter = []
        c_scatter = []

        # Run many betting runs to gather scatter data
        for i in range(5000):
            low_value = random.random()
            x_data, y_data = compute(low_value)
            x_scatter.append(low_value)
            # Grab the ending cash value
            y_scatter.append(y_data[-1])
            # Grab the length of the cash array which is number of bets made in this run
            c_scatter.append(len(y_data))

        ax[1].scatter(x_scatter, y_scatter, alpha=0.05)
        ax[1].set_title('Ending balance')

        ax[2].scatter(x_scatter, c_scatter, alpha=0.05)
        ax[2].set_title('Number of bets')

    plt.show()


main()
