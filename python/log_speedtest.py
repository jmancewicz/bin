#!/usr/bin/env python3

# pip3 install speedtest-cli
import numpy as np
import speedtest
import sqlite3
import time
import matplotlib.pyplot as plt
import matplotlib.dates as mdate
import argparse


def get_speedtest_results():
    test = speedtest.Speedtest()

    print('Loading servers')
    servers = test.get_servers()
    best = test.get_best_server()
    print(f'Found {best["host"]} in {best["country"]}')

    print('Performing download test')
    download_result = test.download()
    print('Performing upload test')
    upload_result = test.upload()
    ping_result = test.results.ping

    return download_result, upload_result, ping_result


def add_result_to_db(db_file, download_result, upload_result, ping_result):
    con = sqlite3.connect(db_file)

    cur = con.cursor()

    epoch_time = int(time.time())

    # Create table
    cur.execute('''CREATE TABLE IF NOT EXISTS speedtest
                   (date int, download real, upload real, ping real)''')

    # Insert a row of data
    cur.execute(f"INSERT INTO speedtest VALUES ({epoch_time},{download_result},{upload_result}"
                f",{ping_result})")

    # Save (commit) the changes
    con.commit()

    # We can also close the connection if we are done with it.
    # Just be sure any changes have been committed or they will be lost.
    con.close()


def plot_db(db_file, bins):
    date, download, ping, upload = get_data_from_db(db_file)
    print(f'There are {len(date)} entries.')

    download = np.array(download) / 1024 / 1024
    upload = np.array(upload) / 1024 / 1024

    x_min = 0
    x_max = np.max(download)

    p_min = 0
    p_max = np.max(ping)

    do_time_plot = False
    number_of_plots = 3 + do_time_plot

    fig, axs = plt.subplots(number_of_plots, 1, figsize=(10, 2.5 * number_of_plots))
    axs[0].set_title('Download (Mb/s)')
    axs[1].set_title('Upload (Mb/s)')
    axs[2].set_title('Ping (ms)')
    axs[0].hist(download, bins=bins, range=(x_min, x_max))
    axs[1].hist(upload, bins=bins, range=(x_min, x_max))
    axs[2].hist(ping, bins=bins, range=(p_min, p_max))

    if do_time_plot:
        secs = mdate.epoch2num(date)

        axs[3].plot_date(secs, download, linestyle='solid', marker='None')
        axs[3].plot_date(secs, upload, linestyle='solid', marker='None')

        # Choose your xtick format string
        date_fmt = '%d-%m-%y %H:%M:%S'
        date_fmt = '%m-%d-%y %H:%M'

        # Use a DateFormatter to set the data to the correct format.
        date_formatter = mdate.DateFormatter(date_fmt)
        axs[3].xaxis.set_major_formatter(date_formatter)

        # Sets the tick labels diagonal so they fit easier.
        fig.autofmt_xdate()

    plt.show()


def get_data_from_db(db_file):
    con = sqlite3.connect(db_file)
    cur = con.cursor()
    date = []
    download = []
    upload = []
    ping = []
    for row in cur.execute('SELECT * FROM speedtest ORDER BY date'):
        date.append(row[0])
        download.append(row[1])
        upload.append(row[2])
        ping.append(row[3])
    con.close()
    return date, download, ping, upload


def add_speedtest_to_db(db_file):

    download_result, upload_result, ping_result = get_speedtest_results()
    add_result_to_db(db_file, download_result, upload_result, ping_result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='interface with nucleus')
    parser.add_argument('pattern', nargs='?', help='Partial extension name')
    parser.add_argument('-a', '--add-speedtest', action='store_true', help='Add test to db')
    parser.add_argument('-p', '--plot-db', action='store_true', help='Plot the db')
    parser.add_argument('-b', '--bins', type=int, help='number of bins', default=50)

    args = parser.parse_args()

    db_file = '/home/jmancewicz/bin/python/speedtest.db'
    if args.add_speedtest:
        add_speedtest_to_db(db_file)
    if args.plot_db:
        plot_db(db_file, args.bins)
