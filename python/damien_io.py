#!/usr/bin/env python3

import argparse
import os
import subprocess
import sys

PIPE = subprocess.PIPE

DAMIEN = 'damien'
DAMIEN_HOST = f'{DAMIEN}:'
TO_DAMIEN = 'todamien'
FROM_DAMIEN = 'fromdamien'
SEND_TO_DAMIEN = None


def rsync(path: str, diff: bool, dry_run: bool):
    if not path.startswith('/'):
        path = os.path.realpath(path)

    if os.path.exists(path) and os.path.isdir(path) and not path.endswith('/'):
        path = f'{path}/'

    print(path)

    src = f'{"" if SEND_TO_DAMIEN else DAMIEN_HOST}{path}'
    dst = f'{DAMIEN_HOST if SEND_TO_DAMIEN else ""}{path}'

    if diff:
        do_diff(src, dst, path)
    else:
        do_rsync(src, dst, dry_run)


def do_rsync(src: str, dst: str, dry_run: bool):
    command = ['rsync']
    command += [f'-avz{"n" if dry_run else ""}']
    command += [src, dst]

    print(' '.join(command))
    subprocess.run(command)


def do_diff(src: str, dst: str, path: str):
    files = get_changed_files(src, dst)

    for file in files:
        command = f'diff {path}{file} < `ssh {DAMIEN} "cat {path}{file}"`'
        print(command)
        subprocess.run(command, shell=True)


def get_changed_files(src: str, dst: str):
    process = subprocess.Popen(['rsync', '-avn', src, dst], stdout=PIPE, stderr=PIPE)
    stdout, stderr = process.communicate()
    files = stdout.decode().split('\n')
    files = [f for f in files if len(f) > 2]

    # slice files to exclude messages
    files = files[2:-2]

    files = list(filter(lambda file: '__pycache__' not in file, files))
    files = list(filter(lambda file: 'source/' in file, files))

    print('#' * 20)
    print('\n'.join(files[:5]))
    print('#' * 20)

    return files


def main():
    global SEND_TO_DAMIEN
    exec_name = os.path.basename(sys.argv[0])
    print(exec_name)
    if exec_name == TO_DAMIEN:
        SEND_TO_DAMIEN = True
    elif exec_name == FROM_DAMIEN:
        SEND_TO_DAMIEN = False
    else:
        print(f'Command is neither {TO_DAMIEN} nor {FROM_DAMIEN}')
        exit(1)

    parser = argparse.ArgumentParser(description='rsync files with damien')
    parser.add_argument('paths', type=str, nargs='*', help='paths')

    parser.add_argument('-n', '--dry-run', action='store_true', help='dry-run')
    parser.add_argument('-d', '--diff', action='store_true', help='dry-run')

    args = parser.parse_args()

    for path in args.paths:
        rsync(path, args.diff, args.dry_run)


if __name__ == '__main__':
    main()
