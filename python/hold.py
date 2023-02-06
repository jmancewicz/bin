#!/usr/bin/env python3

import sys
import glob
import os

command = os.path.basename(sys.argv[0])


def main():
    files = glob.glob('deps/*.user')
    if command == 'hold':
        files = glob.glob('deps/*.user', recursive=True)
    else:
        files = glob.glob('deps/*.user-hold', recursive=True)

    for file in files:
        if command == 'hold':
            new_file = f'{file}-hold'
        else:
            new_file = file[:-5]

        print(f"mv {file} {new_file}")
        os.rename(file, new_file)


if __name__ == '__main__':
    main()
