#!/usr/bin/env python3

import argparse
import datetime
import sqlite3
import time

import matplotlib.dates as mdate
import matplotlib.pyplot as plt
# pip3 install speedtest-cli
import numpy as np
import pytz
import speedtest
from dateutil import tz


def get_speedtest_results():
    test = speedtest.Speedtest()

    print('Loading servers')
    servers = test.get_servers()
    best = test.get_best_server()
    print(f'Found {best["host"]} in {best["country"]}')

    print('Performing download test')
    download = test.download()
    print('Performing upload test')
    upload = test.upload()
    ping = test.results.ping

    return download, upload, ping


def add_result_to_db(db_file, download, upload, ping):
    con = sqlite3.connect(db_file)

    cur = con.cursor()

    epoch_time = int(time.time())

    # Create table
    cur.execute('''CREATE TABLE IF NOT EXISTS speedtest
                   (date int, download real, upload real, ping real)''')

    # Insert a row of data
    cur.execute(f"INSERT INTO speedtest VALUES ({epoch_time},{download},{upload}"
                f",{ping})")

    # Save (commit) the changes
    con.commit()

    # We can also close the connection if we are done with it.
    # Just be sure any changes have been committed or they will be lost.
    con.close()


def moving_average(x, w):
    return np.convolve(x, np.ones(w), 'valid') / w


def plot_db(db_file, bins, time_plot, look_back_days):
    date, download, ping, upload = get_data_from_db(db_file, look_back_days)
    print(f'There are {len(date)} entries.')

    x_min = 0
    x_max = np.max(download)
    x_max = 100

    p_min = 0
    p_max = np.max(ping)
    p_max = 100

    number_of_plots = 3 + time_plot

    fig, axs = plt.subplots(number_of_plots, 1, figsize=(10, 2.5 * number_of_plots))
    axs[0].set_title('Download (Mb/s)')
    axs[1].set_title('Upload (Mb/s)')
    axs[2].set_title('Ping (ms)')
    axs[0].hist(download, bins=bins, range=(x_min, x_max))
    axs[1].hist(upload, bins=bins, range=(x_min, x_max))
    axs[2].hist(ping, bins=bins, range=(p_min, p_max))

    if time_plot:
        days = mdate.epoch2num(date)
        days = adjust_for_time_zone(days)

        # Add grey spans to mark days
        for day in range(int(np.floor(days[0])), int(np.floor(days[-1] + 1)), 2):
            axs[3].axvspan(day, day + 1, facecolor='grey', alpha=0.2)

        axs[3].plot_date(days, download, linestyle='solid', marker='None')
        # axs[3].plot_date(days, upload, linestyle='solid', marker='None')

        span = 40
        download_average = moving_average(download, span)
        days_average = moving_average(days, span)
        axs[3].plot_date(days_average, download_average, linestyle='solid', marker='None')

        # Choose your xtick format string
        date_fmt = '%d-%m-%y %H:%M:%S'
        date_fmt = '%m-%d-%y'

        # Use a DateFormatter to set the data to the correct format.
        tzinfo = tz.gettz('US/Pacific')
        print(tzinfo)
        # date_formatter = mdate.DateFormatter(date_fmt, tz=tzinfo)
        date_formatter = mdate.DateFormatter(date_fmt)
        axs[3].xaxis.set_major_formatter(date_formatter)

        # Sets the tick labels diagonal so they fit easier.
        fig.autofmt_xdate()

    plt.show()


def adjust_for_time_zone(days):
    pacific_now = datetime.datetime.now(pytz.timezone('US/Pacific'))
    days_offset = pacific_now.utcoffset().total_seconds() / 60 / 60 / 24
    days += days_offset
    return days


def get_data_from_db(db_file, look_back_days):
    look_back_time = int(time.time()) - look_back_days * 24 * 60 * 60

    con = sqlite3.connect(db_file)
    cur = con.cursor()
    date = []
    download = []
    upload = []
    ping = []
    for row in cur.execute(f'SELECT * FROM speedtest WHERE date > {look_back_time} ORDER BY date'):
        date.append(row[0])
        download.append(row[1])
        upload.append(row[2])
        ping.append(row[3])
    con.close()

    download = np.array(download) / 1024 / 1024
    upload = np.array(upload) / 1024 / 1024
    return date, download, ping, upload


def add_speedtest_to_db(db_file):
    download, upload, ping = get_speedtest_results()
    add_result_to_db(db_file, download, upload, ping)


def print_speedtest():
    download, upload, ping = get_speedtest_results()
    download = np.array(download) / 1024 / 1024
    upload = np.array(upload) / 1024 / 1024
    print(f'Download {download} (Mb/s), Upload {upload} (Mb/s), Ping {ping} (ms)')
    pass


def print_latest_speedtest(db_file):
    date, download, ping, upload = get_data_from_db(db_file, 365)
    print(f'There are {len(date)} entries.')
    print(
        f'Download {download[-1]:.2f} (Mb/s), Upload {upload[-1]:.2f} (Mb/s), Ping {ping[-1]:.2f} (ms)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='interface with nucleus')
    parser.add_argument('pattern', nargs='?', help='Partial extension name')
    parser.add_argument('-a', '--add-speedtest', action='store_true', help='Add test to db')
    parser.add_argument('-p', '--plot-db', action='store_true', help='Plot the db')
    parser.add_argument('-b', '--bins', type=int, help='number of bins', default=50)
    parser.add_argument('-t', '--time-plot', action='store_true', help='Add time-plot')
    parser.add_argument('-l', '--look-back-days', type=int, default=365,
                        help='Number of days to look back')

    args = parser.parse_args()

    db_file = '/home/jmancewicz/bin/python/speedtest.db'
    if args.add_speedtest:
        add_speedtest_to_db(db_file)
    elif args.plot_db:
        plot_db(db_file, args.bins, args.time_plot, args.look_back_days)
    else:
        print_latest_speedtest(db_file)
        # print_speedtest()
