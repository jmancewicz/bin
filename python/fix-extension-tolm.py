#!/usr/bin/env python3
import os
import sys
import toml
import tomli_w


def fix(ext):
    file = f'source/extensions/{ext}/config/extension.toml'
    print(file)
    with open(file) as fp:
        data = toml.load(fp)
    print(tomli_w.dumps(data))
    get_modules(ext)

def get_modules(ext):
    data = os.system(f"git grep -ho '^from.*import' source/extensions/{ext}/\*.py | grep -v -F "
                     f"'from .' #| cut -d\\  -f2")
    print('data', data)


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        fix(arg)
