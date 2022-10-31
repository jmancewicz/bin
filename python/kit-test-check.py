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
    purge_pycache(fix)
    check_has_scripts_dir(fix)
    check_not_in_scripts(fix)
    check_not_imported(fix)
    check_for_tests_init(fix)
    check_for_scan_for_test_modules(fix)
    check_premake(fix)


def check_has_scripts_dir(fix: bool):
    python_dirs = get_python_dirs()
    for python_dir in python_dirs:
        python_files = glob.glob(f'{python_dir}/*.py')
        python_files = list(filter(lambda x: not x.endswith('/__init__.py'), python_files))
        scripts_dir = f'{python_dir}/scripts'
        tests_dir = f'{python_dir}/tests'
        if len(python_files) > 0 and not os.path.exists(scripts_dir):
            script_files = filter(lambda x: not os.path.basename(x).startswith('test'),
                                  python_files)
            test_files = filter(lambda x: os.path.basename(x).startswith('test'), python_files)
            script_files = ' '.join(script_files)
            test_files = ' '.join(test_files)
            if script_files:
                print(f'Make the dir {scripts_dir} and move {script_files} to it')
            if test_files:
                print(f'Make the dir {tests_dir} and move {test_files} to it')
            if fix:
                if script_files:
                    os.mkdir(scripts_dir)
                    os.system(f'git mv {script_files} {scripts_dir}')

                    init = f'{python_dir}/__init__.py'
                    assert os.path.exists(init)
                    bases = re.findall(r'/(\w+).py', script_files)
                    with open(init) as fp:
                        lines = fp.readlines()
                    output = []
                    for line in lines:
                        for base in bases:
                            line = re.sub(fr'^from \.{base}\b', fr'from .scripts.{base}', line)
                        output.append(line)
                    with open(init, 'w') as fp:
                        fp.writelines(output)

                if test_files:
                    os.mkdir(tests_dir)
                    os.system(f'git mv {test_files} {tests_dir}')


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
        subprocess.Popen(["git", "grep", r"from \.test.*import", "*.py"], stdout=subprocess.PIPE)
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


def check_premake(fix: bool):
    test_dirs = get_test_dirs()
    for test_dir in test_dirs:
        if 'python' not in test_dir:
            continue

        path = test_dir.split(os.path.sep)
        path = os.path.sep.join(path[:3])
        premake = f'{path}/premake5.lua'
        has_scripts = False
        scripts_line_number = 0
        has_tests = False
        tests_line_number = 0
        has_ogn = False
        with open(premake) as fp:
            lines = fp.readlines()
            in_link = False
            for line_number, line in enumerate(lines):
                if re.match(r'.*\bget_ogn_project_information\b.*', line):
                    has_ogn = True
                if line.strip(' \t\n').startswith('}'):
                    in_link = False

                if in_link:
                    if 'python/scripts' in line:
                        has_scripts = True
                        scripts_line_number = line_number

                    if 'python/tests' in line:
                        has_tests = True
                        tests_line_number = line_number

                if line.strip(' \t\n').startswith('repo_build.prebuild_link {'):
                    in_link = True

        if not has_tests:
            print(f'{premake} does not link python/tests')

        if not has_scripts:
            print(f'{premake} does not link python/scripts. You need to fix this manually',
                  'X' * 100)
        elif fix:
            if has_ogn:
                line = lines[scripts_line_number]
                text = '{ "python/scripts", ogn.python_target_path .. "/scripts" },'
                line = re.sub(r'(\s*).*\n', fr'\1{text}\n', line)
                lines[scripts_line_number] = line

            if has_tests:
                if has_ogn:
                    line = lines[tests_line_number]
                    text = '{ "python/tests", ogn.python_target_path .. "/tests" },'
                    line = re.sub(r'(\s*).*\n', fr'\1{text}\n', line)
                    lines[tests_line_number] = line
            else:
                line = lines[scripts_line_number]
                if not line.endswith(r',\n'):
                    line = line.replace(r'\n', r',\n')
                    lines[scripts_line_number] = line
                line = re.sub(r'\bscripts\b', r'tests', line)

                lines.insert(scripts_line_number + 1, line)

            with open(premake, 'w') as fp:
                fp.writelines(lines)


def get_test_dirs():
    test_dirs = glob.glob(f'{ROOT}/**/tests', recursive=True)
    return test_dirs


def get_python_dirs():
    python_dirs = glob.glob(f'{ROOT}/**/python', recursive=True)
    return python_dirs


if __name__ == '__main__':
    args = get_args()
    main(args.fix)
