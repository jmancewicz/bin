#!/usr/bin/env python3

import subprocess

PIPE = subprocess.PIPE

copyright_string_py = \
    """# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
"""

copyright_string_cpp = copyright_string_py.replace('#', '//')


def update():
    # reset()
    files = get_python_files()
    update_files(files)


def update_files(files):
    for file in files:
        update_file(file)


def update_file(file):
    with open(file) as fp:
        lines = fp.readlines()
    print(lines)
    with open(file, 'w') as fp:
        if file.endswith('.py'):
            fp.write(copyright_string_py)
        if file.endswith('.cpp'):
            fp.write(copyright_string_cpp)
        fp.writelines(lines)


def get_python_files():
    process = subprocess.Popen(['git', 'grep', '-L', 'Copyright.*NVIDIA CORPORATION', '*.py',
                                '*.cpp'],
                               stdout=PIPE, stderr=PIPE)
    stdoutput, stderroutput = process.communicate()
    files = stdoutput.decode().split('\n')
    files = [f for f in files if len(f) > 2]
    return files


def reset():
    execute(['git', 'reset', '--hard', 'HEAD'])


def execute(array):
    # print(' '.join(array))
    subprocess.call(array)


if __name__ == '__main__':
    update()
