#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK

import argcomplete
import argparse
import os
import re
import subprocess
import sys
import socket

hostname = socket.gethostname()

PIPE = subprocess.PIPE

REMOTE = 'bytor' if hostname == 'damien' else 'damien'
REMOTE_HOST = f'{REMOTE}:'
TO_REMOTE = 'put'
FROM_REMOTE = 'get'
SEND_TO_REMOTE = None


def rsync(path: str, diff: bool, dry_run: bool):
    # if not path.startswith('/'):
    #     # path = os.path.realpath(path)
    #     path = os.path.join(os.getcwd(), path)

    if os.path.exists(path) and os.path.isdir(path) and not path.endswith('/'):
        path = f'{path}/'

    print(path)

    src = f'{"" if SEND_TO_REMOTE else REMOTE_HOST}{path}'
    dst = f'{REMOTE_HOST if SEND_TO_REMOTE else ""}{path}'

    if diff:
        do_diff(path)
    else:
        do_rsync(src, dst, dry_run)


def do_rsync(src: str, dst: str, dry_run: bool):
    command = ['rsync']
    command += [f'-avz{"n" if dry_run else ""}']
    command += ['--delete']
    command += [src, dst]

    print(' '.join(command))
    subprocess.run(command)


def do_diff(path: str):
    output = subprocess.check_output(f'ssh {REMOTE} "find {path} -type f | xargs -d \'\n\' md5sum"',
                                     shell=True)
    remote_files = output.decode().split('\n')
    remote_files = filter_files(remote_files)
    remote_files = make_dict(remote_files)

    output = subprocess.check_output(f'find {path} -type f | xargs -d \'\n\' md5sum', shell=True)
    local_files = output.decode().split('\n')
    local_files = filter_files(local_files)
    local_files = make_dict(local_files)

    local_keys = set(local_files.keys())
    remote_keys = set(remote_files.keys())

    for file in sorted(local_keys.difference(remote_keys)):
        print(f'local {file}')

    for file in sorted(remote_keys.difference(local_keys)):
        print(f'remote {file}')

    for file in sorted(remote_keys.intersection(local_keys)):
        if local_files[file] != remote_files[file]:
            print(f'diff {file}')
            command = f'ssh {REMOTE} "cat {file}" | diff --color -u - {file}'
            subprocess.run(command, shell=True)


def filter_files(files):
    files = [f for f in files if len(f) > 2]
    files = list(filter(lambda file: '/.' not in file, files))
    files = list(filter(lambda file: '/_' not in file, files))
    files = list(filter(lambda file: '/cmake' not in file, files))
    files = list(filter(lambda file: '/PACKAGE-DEPS.yaml' not in file, files))
    return files


def make_dict(files):
    dictionary = {}
    for file in files:
        md5sum, filename = re.match(r'(\w+)\s+(.*)', file).groups()
        dictionary[filename] = md5sum
    return dictionary


def get_linked_dirs():
    pwd = os.path.realpath(os.getcwd())

    process = subprocess.Popen(['find', '.', '-type', 'l'], stdout=PIPE, stderr=PIPE)
    stdout, stderr = process.communicate()
    files = stdout.decode().split('\n')
    files = [f for f in files if len(f) > 2]
    files = [os.path.realpath(f) for f in files]
    files = [f for f in files if not f.startswith(pwd)]
    print('\n'.join(files))
    return files


def expand_paths(paths):
    for path in paths:
        if not path.startswith('/'):
            path = os.path.join(os.getcwd(), path)
        yield path
        if os.path.exists(path) and os.path.islink(path):
            yield os.path.realpath(path)


def main():
    global SEND_TO_REMOTE
    exec_name = os.path.basename(sys.argv[0])
    if exec_name == TO_REMOTE:
        SEND_TO_REMOTE = True
    elif exec_name == FROM_REMOTE:
        SEND_TO_REMOTE = False
    else:
        print(f'Command is neither {TO_REMOTE} nor {FROM_REMOTE}')
        exit(1)

    parser = argparse.ArgumentParser(description='rsync files with damien')
    parser.add_argument('paths', type=str, nargs='*', help='paths')

    parser.add_argument('-n', '--dry-run', action='store_true', help='dry-run')
    parser.add_argument('-d', '--diff', action='store_true', help='diff')
    parser.add_argument('-l', '--links', action='store_true', help='also rsync sym links sources')
    parser.add_argument('-L', '--only-links', action='store_true', help='only rsync sym links '
                                                                        'sources')

    argcomplete.autocomplete(parser)
    args = parser.parse_args()

    paths = args.paths
    print(paths)
    paths = list(expand_paths(paths))
    print(paths)

    if args.links:
        paths += get_linked_dirs()

    if args.only_links:
        paths = get_linked_dirs()

    for path in paths:
        rsync(path, args.diff, args.dry_run)


if __name__ == '__main__':
    main()
