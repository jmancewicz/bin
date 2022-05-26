#!/usr/bin/env python3
import os
import sys
import re
import inspect

scavenger_file_name = '/tmp/scavenger.used'


def decorator_fun(func):
    scavenger_file_name = '/tmp/scavenger.used'

    def inner(*args, **kwargs):
        with open(scavenger_file_name, 'a+') as fp:
            fp.write(f'{func.__name__}\n')
        return func(*args, **kwargs)

    return inner


def copy_file(file_name):
    lines = []

    dirname = os.path.dirname(os.path.realpath(file_name))
    lines.append(f'import sys\n')
    lines.append(f'sys.path.append("{dirname}")\n\n')

    lines.append(inspect.getsource(decorator_fun))

    with open(file_name) as fp:
        for line in fp.readlines():
            m = re.match(r'^(\s*)def ', line)
            if m:
                lines.append(f'{m.group(1)}@decorator_fun\n')
            lines.append(line)

    tmp_file = f'/tmp/scavenger.py'
    tmp_file = f'/home/jmancewicz/bin/python/_tmp_scavenger.py'
    with open(tmp_file, 'w') as fp:
        fp.writelines(lines)

    return tmp_file


def get_defs(file_name):
    defs = set()
    with open(file_name) as fp:
        for line in fp.readlines():
            m = re.match(r'^\s*def\s+(\w+)', line)
            if m:
                defs.add(m.group(1))
    return defs


def get_used(file_name):
    used = set()
    with open(file_name) as fp:
        for line in fp.readlines():
            used.add(line.strip('\n'))
    return used


def main():
    script = sys.argv[1]
    args = sys.argv[2:]

    if os.path.exists(scavenger_file_name):
        os.unlink(scavenger_file_name)

    tmp_file = copy_file(script)
    os.system(f'python3 {tmp_file} {" ".join(args)}')

    defs = get_defs(script)
    used = get_used(scavenger_file_name)
    print(defs)
    print(used)
    unused = defs.difference(used)
    print('\n'.join(unused))


if __name__ == '__main__':
    main()
