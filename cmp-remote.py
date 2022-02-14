#!/usr/bin/env python3

import os
import subprocess


def get_rsync_files(to_remote):
    path = os.getcwd()

    here = f'{path}/'
    there = f'damien:{path}/'
    if to_remote:
        source = here
        dest = there
        locale = 'there'
    else:
        source = there
        dest = here
        locale = 'here'

    output = subprocess.check_output(
        ['rsync', '-avzn', '--delete', '--update', source, dest]).decode()

    files = output.split('\n')
    # print(list(files))
    files = list(filter(lambda line: not line.startswith('receiving '), files))
    files = list(filter(lambda line: not line.startswith('deleting '), files))
    files = list(filter(lambda line: not line.startswith('sending '), files))
    files = list(filter(lambda line: not line.endswith('/'), files))
    unfiltered_count = len(list(files))
    files = list(filter(lambda line: not line.startswith('venv/'), files))
    files = list(filter(lambda line: not line.startswith('_'), files))
    files = list(filter(lambda line: not line.startswith('.git/objects'), files))
    files = list(filter(lambda line: not line.endswith('.log'), files))
    files = list(filter(lambda line: ' -> ' not in line, files))
    files = list(files)
    files = files[:-4]
    n_files = len(files)
    files = '\n'.join(files)
    print(files)
    print(f'    {n_files} files ({unfiltered_count} unfiltered) would be synced {locale}.')

    return files


if __name__ == '__main__':
    get_rsync_files(to_remote=True)
    get_rsync_files(to_remote=False)
