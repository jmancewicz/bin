#!/usr/bin/env python3
import subprocess
import sys
import os
import re
from termcolor import colored

from extension_utils import get_extension


def main():
    l_name, r_name = sys.argv[1:3]
    l_extension, r_extension = [get_extension(l_name), get_extension(r_name)]
    l_files = get_files_in(f'source/extensions/{l_extension}')
    print(l_files)
    for l_file in l_files:
        r_file = convert_file_name(l_file, l_name, r_name)
        check_file_exists(r_file)
        diff(l_file, r_file)


def diff(l_file, r_file):
    if os.path.exists(l_file) and os.path.exists(r_file):
        subprocess.run(['meld', l_file, r_file])
        # subprocess.run(['clion', 'diff', l_file, r_file])


def check_file_exists(r_file):
    if not os.path.exists(r_file):
        print(colored(f'Not found {r_file}', 'red'))


def convert_file_name(l_file, l_name, r_name):
    r_file = l_file[:]
    r_file = re.sub(rf'{l_name}', r_name, r_file)
    r_file = re.sub(rf'{l_name.upper()}', r_name.upper(), r_file)
    r_file = re.sub(rf'{capitalize(l_name)}', capitalize(r_name), r_file)
    print(l_file, r_file)
    return r_file


def capitalize(word):
    return word[0].upper() + word[1:]


def get_files_in(path):
    result = [os.path.join(dp, f) for dp, dn, filenames in os.walk(path) for f in filenames if
              os.path.splitext(f)[1] != '.so' and '__pycache__' not in dp]
    return result


main()
