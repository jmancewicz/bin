#!/usr/bin/env python3
import sys
import re
import os
import toml


def get_ext_toml(test):
    file = test.replace('exttest_', '')
    file = re.sub('_', '.', file, count=2)

    file = f'source/extensions/{file}/config/extension.toml'
    if not os.path.exists(file):
        print(file)
    assert os.path.exists(file)
    return file


def add_deps(file_path, deps):
    lines = []
    in_deps = 0
    with open(file_path) as fp:
        for line in fp.readlines():
            if in_deps == 1 and not line.startswith('"'):
                for dep in deps:
                    lines.append(f'"{dep}" = {{}}\n')
                in_deps = 2

            if line.startswith('[dependencies]'):
                in_deps = 1
            lines.append(line)

    print(''.join(lines))
    exit()


def parse_log(log_file_path):
    missing = {}
    with open(log_file_path) as fp:
        current_test = None
        for line in fp.readlines():
            m = re.match(r'.*/app/name=(\S+)', line)
            if m:
                current_test = m.group(1)

            m = re.match(r'.*\[Error] \[(\S+).plugin] .*omni::graph::core::IGraphRegistry', line)
            if m:
                ext = m.group(1)
                print(current_test, ext)
                if current_test not in missing.keys():
                    missing[current_test] = set()
                missing[current_test].add(ext)

    for test in missing.keys():
        path = get_ext_toml(test)
        print()
        print(path)
        for add in missing[test]:
            print(f'"{add}" = {{}},')
        add_deps(path, missing[test])

def main():
    parse_log(sys.argv[1])


if __name__ == '__main__':
    main()
