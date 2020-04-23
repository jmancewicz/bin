#!/usr/bin/env python3

import os
import sys
import subprocess


def fix_file(filename):
    if not filename.endswith('.c'):
        return
    new_name = f'{filename}pp'
    if os.path.exists(new_name):
        print(f'{new_name} already exists.')
    else:
        print(filename, new_name)
        output = subprocess.check_output(['git', 'mv', filename, new_name]).decode("utf-8")


if len(sys.argv) > 1:
    files = sys.argv[1:]
else:
    output = subprocess.check_output(['git', 'ls-files', '*.c']).decode("utf-8")
    files = output.split('\n')
    files = [f for f in files if len(f.strip(' ')) > 0]

for arg in files:
    fix_file(arg)
