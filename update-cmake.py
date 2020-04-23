#!/usr/bin/env python3

import glob
import os
import subprocess

text = ''


def _print(s):
    global text
    text += s + '\n'
    # print(s)


def get_newest(base_path):
    list_of_files = glob.glob(base_path)  # * means all if need specific format then *.csv
    latest_file = max(list_of_files, key=os.path.getctime)
    return latest_file


def get_dirs(base_path):
    list_of_files = glob.glob(base_path)  # * means all if need specific format then *.csv
    dirs = set()
    for f in list_of_files:
        p = f.split(os.sep)
        print(p)
        p = os.sep.join(p[:-2])
        print(p)
        dirs.add(p)

    out_files = []
    for dirname in sorted(dirs):
        print(dirname)
        newest = get_newest(f'{dirname}/*/include')
        out_files += [newest]
        print(newest)

    return out_files


def write():
    source_files = set()
    include_dirs = set()

    process = subprocess.Popen(['git', 'ls-files'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout, stderr = process.communicate()
    # stdout, stderr

    output = stdout.decode('utf-8').split('\n')

    for file in output:
        if file.endswith('.h') or  file.endswith('.c') or file.endswith('.cpp') or file.endswith('.cu') or file.endswith(
                '.cuh'):
            dir = os.path.dirname(file)
            path = dir.split(os.sep)
            # include all the parent dirs
            for i in range(1, len(path) + 1):
                pdir = os.sep.join(path[:i])
                include_dirs.add(pdir)

            source_files.add(file)

    project = os.getcwd().split(os.path.sep)[-1]
    _print('set(CMAKE_CUDA_COMPILER /usr/local/cuda-10.2/bin/nvcc)')
    _print('')
    _print('cmake_minimum_required(VERSION 3.15)')
    _print(f'project({project} CUDA CXX)')
    _print('')
    _print('set(CMAKE_CXX_STANDARD 14)')
 #   _print('set(CMAKE_CUDA_COMPILER /usr/local/cuda-10.2/bin/nvcc)')
    _print('')


    paths = ['_build/target-deps', '.', '../h', 'build/version', '/usr/include/qt4/Qt', '/usr/include/qt4/QtCore', '/usr/include/qt4/QtGui']
    for path in paths:
        if os.path.exists(path):
            _print(f'include_directories({path})')

    process = subprocess.Popen(['find', '_build/target-deps', '-name', 'include', '-follow'],
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    stdout, stderr = process.communicate()
    repo_include_dirs = stdout.decode('utf-8').strip('\n').split('\n')
    for d in sorted(repo_include_dirs):
        if d is not '':
            _print(f'include_directories({d})')

    for d in sorted(include_dirs):
        _print(f'include_directories({d})')

    _print('')
    _print(f'add_executable({project}')

    for file in sorted(source_files):
        _print(f'        {file}')

    _print(')')

    cmakelists = 'CMakeLists.txt'
    with open(cmakelists, 'w') as fp:
        fp.write(text)


write()
