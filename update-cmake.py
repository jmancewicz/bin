#!/usr/bin/env python3

import glob
import os
import subprocess


class Project:
    def __init__(self):
        self.text = ''
        self.project = os.getcwd().split(os.path.sep)[-1]
        print(self.project)

    def _print(self, s):
        self.text += s + '\n'
        # print(s)

    def get_newest(self, base_path):
        list_of_files = glob.glob(base_path)  # * means all if need specific format then *.csv
        latest_file = max(list_of_files, key=os.path.getctime)
        return latest_file

    def get_dirs(self, base_path):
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
            newest = self.get_newest(f'{dirname}/*/include')
            out_files += [newest]
            print(newest)

        return out_files

    def add(self, kind, name, files):
        self._print('')
        self._print(f'add_{kind}({name}')

        for file in sorted(files):
            self._print(f'        {file}')

        self._print(')')

    def add_header(self):
        self._print('set(CMAKE_CUDA_COMPILER /usr/local/cuda-10.2/bin/nvcc)')
        self._print('')
        self._print('cmake_minimum_required(VERSION 3.15)')
        self._print(f'project({self.project} CUDA CXX)')
        self._print('')
        self._print('set(CMAKE_CXX_STANDARD 14)')
        self._print('')

    def get_source_files(self):
        process = subprocess.Popen(['git', 'ls-files'], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        # stdout, stderr

        output = stdout.decode('utf-8').split('\n')

        source_files = set()
        include_dirs = set()
        for file in output:
            if file.endswith('.h') or file.endswith('.c') or file.endswith('.cpp') or file.endswith(
                    '.cu') or file.endswith('.cuh'):
                path = os.path.dirname(file).split(os.sep)
                # include all the parent dirs
                for i in range(1, len(path) + 1):
                    pdir = os.sep.join(path[:i])
                    include_dirs.add(pdir)
                source_files.add(file)

        return source_files, include_dirs

    def add_include_dirs(self, include_dirs):
        paths = ['_build/target-deps', '.', './h', '../h', 'build/version', '/usr/include/qt4/Qt',
                 '/usr/include/qt4/QtCore', '/usr/include/qt4/QtGui']
        for path in paths:
            if os.path.exists(path):
                self._print(f'include_directories({path})')

        process = subprocess.Popen(['find', '_build/target-deps', '-name', 'include', '-follow'],
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        repo_include_dirs = stdout.decode('utf-8').strip('\n').split('\n')

        for d in sorted(repo_include_dirs):
            if d is not '':
                self._print(f'include_directories({d})')

        for d in sorted(include_dirs):
            self._print(f'include_directories({d})')

    def write(self):
        self.add_header()

        source_files, include_dirs = self.get_source_files()

        self.add_include_dirs(include_dirs)

        self.add('executable', self.project, source_files)

        cmakelists = 'CMakeLists.txt'
        with open(cmakelists, 'w') as fp:
            fp.write(self.text)


project = Project()
project.write()
