#!/usr/bin/env python3
import argparse
import argcomplete
import glob
import re
import os
import subprocess

ROOT = 'source/extensions'


def get_args():
    parser = argparse.ArgumentParser(description='interface with jira')

    parser.add_argument('-f', '--fix', action='store_true')

    argcomplete.autocomplete(parser)
    parsed_args = parser.parse_args()
    return parsed_args


def main(fix: bool):
    os.system('git reset --hard')
    # purge_pycache(fix)
    # check_not_in_scripts(fix)
    # check_not_imported(fix)
    # check_for_tests_init(fix)
    check_for_scan_for_test_modules(fix)


def purge_pycache(fix: bool):
    if fix:
        os.system(f'find {ROOT} -name __pycache__ | xargs rm -rf')
        for i in range(10):
            os.system(f'find {ROOT} -type d -empty | xargs rm -rf')


def check_not_in_scripts(fix: bool):
    test_dirs = get_test_dirs()
    for test_dir in test_dirs:
        if 'python' in test_dir and not test_dir.endswith('python/tests'):
            python_dir = re.sub(f'/python/.*', '/python/', test_dir)
            print(f'Move {test_dir} to the python directory {python_dir}')
            if fix:
                os.system(f'git mv {test_dir} {python_dir}')


def check_not_imported(fix: bool):
    lines = (
        subprocess.Popen(["git", "grep", r"from \.tests.*import", "*.py"], stdout=subprocess.PIPE)
        .stdout.read()
        .decode("utf8")
    ).split('\n')

    lines = lines[:-1]
    for line in lines:
        file, grep = line.split(':')

        if '/tests/' not in file:
            print(f'{file}:{grep}')
            if fix:
                with open(file) as fp:
                    file_lines = fp.readlines()
                file_lines = list(filter(lambda x: not x.startswith(grep), file_lines))
                with open(file, 'w') as fp:
                    fp.writelines(file_lines)


def check_for_tests_init(fix: bool):
    test_dirs = get_test_dirs()
    for test_dir in test_dirs:
        init = f'{test_dir}/__init__.py'
        if not os.path.exists(init):
            print(f'{init} does not exists')
            if fix:
                write_tests_init(init)
                os.system(f'git add {init}')


def check_for_scan_for_test_modules(fix: bool):
    lines = (
        subprocess.Popen(["git", "grep", "-L", "scan_for_test_modules", "*/tests/__init__.py"],
                         stdout=subprocess.PIPE)
        .stdout.read()
        .decode("utf8")
    ).split('\n')

    lines = lines[:-1]
    for file_name in lines:
        print(f'{file_name} does have scan_for_test_modules')
        if fix:
            write_tests_init(file_name)


def write_tests_init(file_name):
    text = '''# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

"""
Presence of this file allows the tests directory to be imported as a module so that all of its contents
can be scanned to automatically add tests that are placed into this directory.
"""
scan_for_test_modules = True
'''

    with open(file_name, 'w') as fp:
        fp.write(text)


def get_test_dirs():
    test_dirs = glob.glob(f'{ROOT}/**/tests', recursive=True)
    return test_dirs


if __name__ == '__main__':
    args = get_args()
    main(args.fix)
