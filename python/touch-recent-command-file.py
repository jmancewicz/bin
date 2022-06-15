#!/usr/bin/env python3

import subprocess
import os
import re


def main():
    root = os.getcwd()
    path = f"{root}/source/extensions"
    file = get_last_saved_file(path)
    m = re.match(fr'({path}/[^/]+).*', file)
    if m:
        node_path = m.group(1)
        commands_file = get_command_file(node_path)
        touch(commands_file)


def touch(file_name):
    print(f'touching {file_name}')
    os.utime(file_name, None)


def get_command_file(path):
    args = fr"find {path} -name commands.py"
    args = fr"find {path} -name extension.py"
    process = subprocess.Popen(args, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = process.communicate()
    file = out.decode().split("\n")[0]
    return file


def get_last_saved_file(path):
    args = fr"find {path} " \
           "-name *.cpp -or " \
           "-name *.h -or " \
           "-name *.cu -or " \
           "-name *.cuh -or " \
           "-name *.cuh | xargs ls -1t"
    process = subprocess.Popen(args, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = process.communicate()
    file = out.decode().split("\n")[0]
    return file


if __name__ == '__main__':
    main()
