#!/usr/bin/env python3

import sys
import os
import subprocess
from subprocess import PIPE


# Find all links that contain the word debug in the target
# and replace them with the word release.
def replace_debug_links(text):
    return text.replace('debug', 'release')


def get_linked_dirs():
    pwd = os.path.realpath(os.getcwd())
    print(pwd)
    process = subprocess.Popen(['find', '_build', '-type', 'l'], stdout=PIPE, stderr=PIPE)
    stdout, stderr = process.communicate()
    files = stdout.decode().split('\n')
    files = [f for f in files if len(f) > 2]
    # files = [os.path.realpath(f) for f in files]
    # files = [f for f in files if not f.startswith(pwd)]
    print('\n'.join(files))
    return files


def main():
    dirs = get_linked_dirs()
    # print(dirs)


if __name__ == '__main__':
    main()
