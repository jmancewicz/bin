#!/usr/bin/env python3

import argparse
import sys
import os.path
import re
from subprocess import check_output

parser = argparse.ArgumentParser(description='sort libs depending on symbals')
parser.add_argument('files', type=str, nargs='*', help='input files')
args = parser.parse_args()

need = dict()
text = dict()


def lib_name(file_name):
    return re.sub(r'.*/lib', '', file_name).replace('.a', '')


def populate(file_name):
    # global have
    global need
    global text
    lib = lib_name(file_name)

    output = check_output(['nm', '-C', file_name]).decode("utf-8").strip(' \n').split('\n')
    for o in output:
        if len(o) > 19:
            type, value = (o[17], o[19:])
            if value.startswith('std::'):
                continue
            # if type == 'T' or type == 'U':
            #     print(f'{type}::{value}')
            if type == 'T':
                if value in text.keys() and text[value] != lib:
                    print(f'{value} in {lib} and {text[value]}')
                    assert value not in text.keys()
                text[value] = lib
            if type == 'U':
                need[lib].append(value)


def main():
    global need
    global text
    paths = set()
    for file_name in args.files:
        lib = lib_name(file_name)
        need[lib] = list()
        paths.add(os.path.dirname(file_name))
        # populate(file_name)

    depends = dict()
    for file_name in args.files:
        lib = lib_name(file_name)
        depends[lib] = set()
        for needed in need[lib]:
            if needed in text.keys() and text[needed] != lib:
                depends[lib].add(text[needed])
        print(f'{lib} needs {depends[lib]}')

    libs = depends.keys()

    class LibKey:
        def __init__(self, obj, *args):
            self.obj = obj

        def __lt__(self, other):
            return other.obj in depends[self.obj]

        def __gt__(self, other):
            return self.obj in depends[other.obj]

        def __eq__(self, other):
            return False

        def __le__(self, other):
            return False

        def __ge__(self, other):
            return False

        def __ne__(self, other):
            return False

    class PathKey:
        def __init__(self, obj, *args):
            self.obj = obj

        def __lt__(self, other):
            return len(self.obj) < len(other.obj)

        def __gt__(self, other):
            return len(self.obj) > len(other.obj)

        def __eq__(self, other):
            return len(self.obj) == len(other.obj)

        def __le__(self, other):
            return len(self.obj) <= len(other.obj)

        def __ge__(self, other):
            return len(self.obj) >= len(other.obj)

        def __ne__(self, other):
            return len(self.obj) != len(other.obj)

    print('%' * 30)

    print('"' + '",\n"'.join(sorted(libs, key=LibKey)) + '"')
    print('"' + '",\n"'.join(sorted(paths, key=PathKey)) + '"')


main()
