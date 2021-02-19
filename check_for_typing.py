#!/usr/bin/env python3

from typing import Tuple, List
import sys
import re
import numpy as np

current_file = ''
current_line = 0


def blank():
    pass


def decompose(matrix: np.array) -> Tuple[np.array, np.array, np.array, np.array]:
    pass


def check_files(files: List[str]
                ) -> None:
    for file in files:
        check_file(file)


def check_file(file: str) -> None:
    global current_file
    current_file = file

    if not file.endswith('.py'):
        return
    check_def(file)


def check_def(file: str) -> None:
    global current_line

    with open(file) as fp:
        lines = fp.readlines()
        def_line = ''
        current_line = 0
        for i, line in enumerate(lines):
            line = line.strip('\n')

            if len(def_line) > 0:
                m = re.match(r'\s*def\s+\w+\([^)]*\)[^:]*:', def_line)
                if m:
                    check_def_line(def_line)
                    def_line = ''
                else:
                    def_line += line

            m = re.match(r'^\s*def\s+\w+\(', line)
            if m:
                def_line = line
                current_line = i + 1


def tuple_test(a: Tuple[int, float], b: Tuple[int, float]) -> None:
    pass


def check_def_line(line: str) -> None:
    line = re.sub(r'\s+', ' ', line)
    check_def_args_type(line)
    check_def_return_type(line)


def check_def_args_type(line: str) -> None:
    m = re.match(r'.*\((.*)\)', line)
    if m:
        args = m.group(1)
        # Remove args in list because we want to split on commas
        args = re.sub(r'\[[^]]*]', '[]', args)
        args = args.split(',')
        for i, arg in enumerate(args):
            if not arg_empty(arg) and  not arg_self(arg) and not arg_has_type(arg):
                error(f'Missing type for arg {i}.')


def check_def_return_type(line: str) -> None:
    if is_init(line):
        return

    m = re.match(r'.*\)(.*:)', line)
    if m:
        return_type = m.group(1)
        if not has_return_type(return_type):
            error(f'Missing return type.')


def is_init(line: str) -> bool:
    m = re.match(r'\s*def __init__\(', line)
    return True if m else False


def error(line: str) -> None:
    print(f'{current_file}:{current_line} {line}')


def arg_empty(line: str) -> bool:
    m = re.match(r'.*\S', line)
    return False if m else True


def arg_self(line: str) -> bool:
    m = re.match(r'\s*self\s*', line)
    return True if m else False


def arg_has_type(line: str) -> bool:
    # Accept (a: int) and (a = 2.0)
    m = re.match(r'.+[:=].+', line)
    return True if m else False


def has_return_type(line: str) -> bool:
    m = re.match(r'\s*->\s*\S+.*:', line)
    return True if m else False


if __name__ == '__main__':
    check_files(sys.argv[1:])
