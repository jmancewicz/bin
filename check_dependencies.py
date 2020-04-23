#!/usr/bin/env python3

import sys
import os
import glob


def is_outdated(o_file: str, d_file: str):
    o_time = os.path.getmtime(o_file)

    with open(d_file) as fp:
        for line in fp.readlines():
            line = line.strip(' \\\n')
            for s_file in line.split(' '):
                if s_file.startswith('../../../'):
                    s_file = s_file.replace('../../../', '')
                    if s_file.endswith(':'):
                        continue
                    s_time = os.path.getmtime(s_file)
                    if s_time > o_time:
                        print(f'{s_file} is newer.')
                        return True
        return False


def check(o_file: str):
    o_file = os.path.realpath(o_file)
    if not o_file.endswith('.o'):
        print(f'{o_file} is not an object file.')
        return

    if not os.path.exists(o_file):
        print(f'{o_file} does not exist.')
        return

    d_file = o_file[:-2] + '.d'
    if not os.path.exists(d_file):
        print(f'{d_file} does not exist.')
        return

    if is_outdated(o_file, d_file):
        print(f'Remove {o_file}')
        os.remove(o_file)


for arg in sys.argv[1:]:
    for a in glob.glob(arg):
        check(a)
