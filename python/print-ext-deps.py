#!/usr/bin/env python3

"""
Print the extension dependencies for the listed extensions.

print-ext-deps omni.deform.nonlinear
"""


import toml
import sys
import glob
import re


class Deps:
    def __init__(self):
        self._deps = {}
        self._shown = set()

        files = glob.glob('./**/extension.toml', recursive=True)
        for file in files:
            if '[ext_id]' in file:
                continue

            m = re.match(r'.*/([\w.]+)[^/]*/config/extension.toml', file)
            if not m:
                print(file)
            assert m
            ext = m.group(1)
            with open(file) as fp:
                data = toml.load(fp)
                if 'dependencies' in data.keys():
                    self._deps[ext] = list(data['dependencies'].keys())
                else:
                    self._deps[ext] = []

    def print_tree(self, arg, depth=0):
        print('    ' * depth, arg)
        if depth == 0:
            self._shown = set()

        if arg in self._shown:
            return

        self._shown.add(arg)

        if arg in self._deps.keys():
            for dep in self._deps[arg]:
                self.print_tree(dep, depth + 1)
        else:
            print('    ' * depth, 'Not Found')


def main():
    deps = Deps()
    for arg in sys.argv[1:]:
        deps.print_tree(arg)


if __name__ == '__main__':
    main()
