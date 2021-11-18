#!/usr/bin/env python3

"""
Make a declaration only header from the database header file that includes initialization so can
only be included in one computational unit.
"""

import glob
import os
import re


def get_declaration_file(ogn_file: str) -> str:
    return ogn_file.replace('.ogn', 'DatabaseDeclaration.h')


def get_header_file(ogn_file: str) -> str:
    return os.path.basename(ogn_file).replace('.ogn', 'Database.h')


def write_declaration_file(header_file: str):
    declaration_file = get_declaration_file(header_file)


def process(ogn_file, include_dir):
    header_file = get_header_file(ogn_file)
    header_path = os.path.join(include_dir, header_file)
    if not os.path.exists(header_path):
        print(f'Header file {header_path} not found.')
        return

    declaration_file = get_declaration_file(ogn_file)
    print(header_path)
    print(declaration_file)

    with open(header_path) as fp:
        lines = fp.readlines()

    # filter out initializations
    lines = [l for l in lines if not l.startswith('ogn::AttributeInitializer')]

    lines = filter_out_constructor_definition(lines)
    lines = filter_out_static_definitions(lines)
    lines = filter_out_state_manager(lines)
    lines = filter_out_defines(lines)

    with open(declaration_file, 'w') as fp:
        fp.writelines(lines)


def filter_out_constructor_definition(lines):
    new_lines = []
    in_constructor = False
    for line in lines:
        constructor_line = False
        if re.match(r'^    Ogn\w+Database.*', line):
            line = line.replace(')', ');')
            constructor_line = True

        if not in_constructor:
            new_lines.append(line)

        if constructor_line:
            in_constructor = True

        if line.startswith('    }'):
            in_constructor = False

    lines = new_lines
    return lines


def filter_out_static_definitions(lines):
    new_lines = []
    in_constructor = False
    for line in lines:
        constructor_line = False
        if re.match(r'^    static .*\)', line) or line.startswith('    bool validate'):
            line = re.sub(r'\).*', ');', line)
            constructor_line = True

        if not in_constructor:
            new_lines.append(line)

        if constructor_line:
            in_constructor = True

        if line.startswith('    }'):
            in_constructor = False

    lines = new_lines
    return lines


def filter_out_defines(lines):
    new_lines = []
    in_constructor = False
    for line in lines:
        if line.startswith('#define'):
            in_constructor = True

        if not in_constructor:
            new_lines.append(line)

        if line.startswith('}'):
            in_constructor = False

    lines = new_lines
    return lines


def filter_out_state_manager(lines):
    new_lines = []
    for line in lines:
        if not line.startswith('ogn::StateManager'):
            new_lines.append(line)

    lines = new_lines
    return lines


def find_root():
    d = os.path.realpath(os.path.curdir).split(os.path.sep)

    while not os.path.exists(os.path.join(os.path.sep, *d, '.git')):
        if len(d) == 1:
            return
        d = d[:-1]

    return os.path.join(os.path.sep, *d)


def get_include_dir():
    root = find_root()
    p = os.path.join(root, '_build/ogn/include')
    assert os.path.exists(p)
    return p


def get_ogn_files():
    return glob.glob('**/*.ogn', recursive=True)


def main():
    include_dir = get_include_dir()
    for ogn_file in get_ogn_files():
        process(ogn_file, include_dir)


main()
