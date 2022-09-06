#!/usr/bin/env python3

import glob
import os.path
import re
import sys

from termcolor import colored


def main():
    exts = get_exts()
    exts = sorted(exts)
    print('\n'.join(exts))


def get_exts():
    exts = []
    ext_files = get_etx_files()

    if len(sys.argv) > 1:
        ext_files = list(filter(lambda x: sys.argv[1] in x, ext_files))

    for ext_file in ext_files:
        exts += get_ext(ext_file)
    return exts


def get_ext(ext_file):
    names = []
    version = None
    with open(ext_file) as fp:
        for line in fp:
            m = re.match(r'version\s*=\s*"(.*)"', line)
            if m:
                version = m.group(1)
            m = re.match(r'name\s*=\s*"(.*)"', line)
            if m:
                names.append(m.group(1))

    if len(names) == 0 or version is None:
        print(f'{ext_file} has issues {len(names)} names and version {version}.')
    # assert len(names) > 0
    # assert version is not None

    if version is not None:
        target = 'unknown'
        location = 'cache' if "/.cache/ov" in ext_file else 'packman-repo'

        if 'source/extensions' in ext_file:
            target = colored('source', 'green')

        elif 'debug/' in ext_file:
            target = colored(f'{location} (debug)', 'red')
        elif 'release/' in ext_file:
            target = colored(f'{location} (release)', 'yellow')
        else:
            target = colored(f'{location} (generic)', 'blue')
 
        exts = [f'{name}-{version} {target} {ext_file}' for name in names]
    else:
        exts = []
    return exts


def get_etx_files():
    files = glob.glob('./**/extension.toml', recursive=True)
    cache_files = glob.glob('/home/jmancewicz/.cache/ov/exts/**/extension.toml', recursive=True)

    files = [os.path.realpath(file) for file in files + cache_files]
    files = list(set(files))
    return files


if __name__ == '__main__':
    main()
