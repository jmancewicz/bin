import datetime as dt
import glob
import os.path
import re

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


def plot_data(data):
    test_data = [(dt.datetime(2018, 7, 17, 0, 15), dt.datetime(2018, 7, 17, 0, 30), 'sleep'),
                 (dt.datetime(2018, 7, 17, 0, 30), dt.datetime(2018, 7, 17, 0, 45), 'eat'),
                 (dt.datetime(2018, 7, 17, 0, 45), dt.datetime(2018, 7, 17, 1, 0), 'work'),
                 (dt.datetime(2018, 7, 17, 1, 0), dt.datetime(2018, 7, 17, 1, 30), 'sleep'),
                 (dt.datetime(2018, 7, 17, 1, 15), dt.datetime(2018, 7, 17, 1, 30), 'eat'),
                 (dt.datetime(2018, 7, 17, 1, 30), dt.datetime(2018, 7, 17, 1, 45), 'work')
                 ]

    cats = [d[2] for d in data]
    cats = sorted(list(set(cats)))
    print(cats)

    index = dict([(c, i) for i, c in enumerate(cats)])

    mpl_colors = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']

    vertices = []
    colors = []
    for d in data:
        idx = index[d[2]]
        v = [(mdates.date2num(d[0]), idx - .4),
             (mdates.date2num(d[0]), idx + .4),
             (mdates.date2num(d[1]), idx + .4),
             (mdates.date2num(d[1]), idx - .4),
             (mdates.date2num(d[0]), idx - .4)]
        vertices.append(v)

        colors.append(mpl_colors[idx % len(mpl_colors)])

    bars = PolyCollection(vertices, facecolors=colors, edgecolor='black')

    fig, ax = plt.subplots()
    ax.add_collection(bars)
    ax.autoscale()
    loc = mdates.MinuteLocator(byminute=[0])
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.AutoDateFormatter(loc))

    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats)
    plt.show()


def get_data_from_logs():
    files = glob.glob(os.path.join(os.path.expanduser('~'), 'logs', '*/*.log'))

    data = []
    for file in files:
        print(file)
        task, year, month, day, hour, minute, second = parse_file_name(file)
        with open(file) as fp:
            line = fp.readline()
            platform, duration = re.match(r'(\S+)\s+(\d+).*', line).groups()
            duration = int(duration)
            print(line, end='')

        time_change = dt.timedelta(seconds=duration)
        data += [(dt.datetime(year, month, day, hour, minute, second),
                  dt.datetime(year, month, day, hour, minute, second) + time_change, task)]
    print(files)
    return data


def parse_file_name(file_name):
    m = re.match(r'.*/logs/([^/]+)/(\d{4}).(\d{2}).(\d{2}).(\d{2}).(\d{2}).(\d{2})..*', file_name)
    assert m
    task, year, month, day, hour, minute, second = m.groups()
    return task, int(year), int(month), int(day), int(hour), int(minute), int(second)


def main():
    data = get_data_from_logs()
    plot_data(data)


if __name__ == '__main__':
    main()
