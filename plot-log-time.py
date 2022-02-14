import datetime as dt
import glob
import os.path
import re

import matplotlib.dates as dates
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


def plot_data(data_dict):
    num_items = len(data_dict.keys())

    # Gather cats outside of plot in case some days don't have all cats
    cats = [d[2] for data in data_dict.values() for d in data]
    cats = sorted(list(set(cats)))

    f, axs = plt.subplots(num_items, 1, sharex=True, figsize=(10, 2.5 * num_items))

    for i, title in enumerate(sorted(data_dict.keys())):
        sub_plot_data(title, data_dict[title], axs[i], cats)

    plt.show()


def plot_hist(data_dict):
    kit_hist_data = gather_data_for_cat(data_dict, 'kit')
    build_hist_data = gather_data_for_cat(data_dict, 'build.sh')

    f, axs = plt.subplots(1, 1, sharex="False", figsize=(10, 7))
    axs.hist(kit_hist_data, bins=20)
    f, axs = plt.subplots(1, 1, sharex="False", figsize=(10, 7))
    axs.hist(build_hist_data, bins=20)
    plt.show()


def gather_data_for_cat(data_dict, cat):
    data = [d[3] for data in data_dict.values() for d in data if d[2] == cat]
    print(data)
    return data


def sub_plot_data(title, data, ax, cats):
    index = dict([(c, i) for i, c in enumerate(cats)])

    mpl_colors = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']

    vertices = []
    colors = []
    for d in data:
        idx = index[d[2]]
        v = [(dates.date2num(d[0]), idx - .4),
             (dates.date2num(d[0]), idx + .4),
             (dates.date2num(d[1]), idx + .4),
             (dates.date2num(d[1]), idx - .4),
             (dates.date2num(d[0]), idx - .4)]
        vertices.append(v)

        colors.append(mpl_colors[idx % len(mpl_colors)])

    edgecolor = 'black'
    edgecolor = colors
    bars = PolyCollection(vertices, facecolors=colors, edgecolor=edgecolor)

    ax.set_title(title)

    ax.add_collection(bars)
    ax.autoscale()

    ax.xaxis.set_major_locator(dates.HourLocator(interval=2))  # every hour
    ax.xaxis.set_major_formatter(dates.DateFormatter('%H:%M'))

    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats)


def get_data_from_logs():
    files = glob.glob(os.path.join(os.path.expanduser('~'), 'logs', '*/*.log'))

    data = dict()
    for file in files:
        task, year, month, day, hour, minute, second, key = parse_file_name(file)

        if key not in data.keys():
            data[key] = []

        with open(file) as fp:
            line = fp.readline()
            platform, duration = re.match(r'(\S+)\s+(\S+).*', line).groups()
            duration = parse_duration(duration)
        time_change = dt.timedelta(seconds=duration)

        # Ignore the date so that the time's line up
        year, month, day = 2022, 1, 1
        data[key] += [(dt.datetime(year, month, day, hour, minute, second),
                       dt.datetime(year, month, day, hour, minute, second) + time_change, task,
                       duration)]
    return data


def parse_duration(duration):
    # Try as a float
    m = re.match(r'^[\d.]+$', duration)
    if m:
        duration = float(duration)
        return duration

    # Try as H:M-H:M
    m = re.match(r'(\d+):(\d+)-(\d+):(\d+)$', duration)
    if m:
        hour_start, minute_start, hour_end, minute_end = [int(i) for i in m.groups()]
        if hour_end < hour_start:
            hour_end += 12

        duration = ((hour_end - hour_start) * 60 + minute_end - minute_end) * 60
        return duration

    # Try as H:M- (open ended)
    m = re.match(r'(\d+):(\d+)-$', duration)
    if m:
        hour_start, minute_start = [int(i) for i in m.groups()]

        now = dt.datetime.now()

        hour_end = now.hour
        minute_end = now.minute

        if hour_end < hour_start:
            hour_end += 12

        duration = ((hour_end - hour_start) * 60 + minute_end - minute_start) * 60
        return duration
    assert False


def parse_file_name(file_name):
    m = re.match(r'.*/logs/([^/]+)/(\d{4}).(\d{2}).(\d{2}).(\d{2}).(\d{2}).(\d{2})..*', file_name)
    assert m
    task, year, month, day, hour, minute, second = m.groups()
    print(task, year, month, day, hour, minute, second, file_name)
    key = f'{year}-{month}-{day}'
    return task, int(year), int(month), int(day), int(hour), int(minute), int(second), key


def main():
    data = get_data_from_logs()
    plot_data(data)
    # plot_hist(data)


if __name__ == '__main__':
    main()


def test():
    import numpy as np
    # First create some toy data:
    x = np.linspace(0, 2 * np.pi, 400)
    y = np.sin(x ** 2)

    # Create two subplots and unpack the output array immediately
    f, (ax1, ax2) = plt.subplots(1, 2, sharey="True")
    ax1.plot(x, y)
    ax1.set_title('Sharing Y axis')
    ax2.scatter(x, y)

    plt.show()
