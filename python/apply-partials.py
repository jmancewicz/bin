#!/usr/bin/env python3

import sys
import os


def main(patch_file):
    partials = []
    with open(patch_file) as fp:
        lines = fp.readlines()
        for line in lines:
            if line.startswith('diff'):
                partials.append([])
            partials[-1].append(line)

    for i, partial in enumerate(partials):
        file_name = f'patch_{i}'
        with open(file_name, 'w') as fp:
            fp.writelines(partial)

        # continue
        if os.system(f'git apply {file_name}') == 0:
            os.remove(file_name)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        main(sys.argv[1])
