#!/usr/bin/env python3

import re
import sys
import subprocess


def find_prints(lines, names_only):
    current_file = None
    for line in lines:
        m = re.match(r'diff --git a/.* b/(.*)', line)
        if m:
            current_file = m.group(1)

        if current_file is None:
            continue

        m = re.match(r'\+.*(\sprint\b|\sprintf\b|\bcout\b)', line)
        if m:
            if names_only:
                print(current_file)
                current_file = None
            else:
                print(f'{current_file}:{line}')


def main():
    if len(sys.argv) > 1:
        names_only = '-l' in sys.argv[1:]
        args = [a for a in sys.argv[1:] if not a.startswith('-')]
        diffs = subprocess.run(['git', 'diff', *args],
                               stdout=subprocess.PIPE).stdout.decode('utf-8').split('\n')
        find_prints(diffs, names_only)


if __name__ == '__main__':
    main()
