#!/usr/bin/env python3
import argparse
import glob
import os
import argcomplete
import re

TEST_DIR_PATH = "./_build/linux-x86_64/release"
TEST_PATH = os.path.join(TEST_DIR_PATH, "tests-*.sh")

hle = r'sed "s,\berror\b,$(tput setaf 1)&$(tput sgr0),gi;' \
      r' s,\bwarning\b,$(tput setaf 3)&$(tput sgr0),gi;' \
      r' s,\bbuilding\b,$(tput setaf 2)&$(tput sgr0),gi;' \
      r' s,\bFAIL\b,$(tput setaf 1)&$(tput sgr0),gi;' \
      r' s,\bok\b,$(tput setaf 2)&$(tput sgr0),gi;' \
      r' s,Matched fail patterns in stdout.*,$(tput setaf 1)&$(tput sgr0),gi" '


def get_args():
    parser = argparse.ArgumentParser(description='interface with jira')

    parser.add_argument('-a', '--all', action='store_true', help='test all files')
    parser.add_argument('-l', '--list', action='store_true')
    parser.add_argument('-L', '--loud', action='store_true')
    parser.add_argument('-s', '--show', action='store_true')
    tests = list(sorted(get_test_files().keys()))
    parser.add_argument('-f', '--file', type=str, nargs='+', choices=tests)
    parser.add_argument('-t', '--tests', type=str, nargs='+')

    argcomplete.autocomplete(parser)
    parsed_args = parser.parse_args()
    return parsed_args


def get_test_files():
    tests = glob.glob(TEST_PATH)
    tests = [os.path.basename(test) for test in tests]

    count = {}
    for test in tests:
        name = test.split('.')[-2]
        if name not in count.keys():
            count[name] = 0
        count[name] += 1

    output = {}
    for test in tests:
        name = test.split('.')[-2]
        if count[name] > 1:
            name = '.'.join(test.split('.')[-3:-1])
        output[name] = test

    return output


def get_test_py_files(file):
    file = re.match(r'tests-(.*).sh', file).group(1)
    file = f"source/extensions/{file}/python/**/tests/test*.py"
    files = glob.glob(file, recursive=True)
    return files


def get_tests_in_file(file):
    with open(file) as fp:
        lines = fp.readlines()

    tests = []
    for line in lines:
        m = re.match(r"^[\w\s]+\bdef (test\w+).*", line)
        if m:
            tests.append(m.group(1))

    return tests


def main():
    args = get_args()

    files = []
    if args.file:
        files += args.file

    test_files = get_test_files()
    if args.all:
        files += sorted(test_files.keys())

    if args.list:
        if len(files) > 0:
            for file in files:
                full_file = test_files.get(file)
                test_py_files = get_test_py_files(full_file)
                for test_py_file in test_py_files:
                    print(test_py_file)
                    tests = get_tests_in_file(test_py_file)
                    for test in tests:
                        print(f'{file}: {test}')
            return
        else:
            print('\n'.join(sorted(test_files.keys())))
            return

    if args.show:
        print('\n'.join(sorted(test_files.values())))
        return

    if len(files) > 0:
        results = {}
        for file in files:
            full_file = test_files.get(file)

            if args.tests:
                test = args.tests[0]
                full_file = os.path.join(TEST_DIR_PATH, full_file)
                command = f'{full_file} -f {test}'
            else:
                command = f'./repo.sh test -f {full_file}'

            print(command)
            if not args.loud:
                command += r'|grep -v startup' \
                           r'|grep -v shutdown' \
                           r'|grep -v unloadPlugin' \
                           r'|grep -v Warning' \
                           r'|grep -v "^>>>"' \
                           r'|skip-repeated-errors'
            command += fr'|{hle}'
            result = os.system(command)
            results[file] = result

        for file, result in results.items():
            print(f"Returned Value for {file}: {result}")


if __name__ == '__main__':
    main()
