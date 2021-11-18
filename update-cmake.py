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
        nvcc = self.get_nvcc()
        self._print(f'set(CMAKE_CUDA_COMPILER {nvcc})')
        self._print('')
        self._print('cmake_minimum_required(VERSION 3.15)')
        self._print(f'project({self.project} CUDA CXX)')
        self._print('')
        self._print('set(CMAKE_CXX_STANDARD 14)')
        self._print('set(CMAKE_CUDA_STANDARD 14)')
        self._print('')

    def get_nvcc(self) -> str:
        return '/usr/local/cuda/bin/nvcc'
        for dirname in ['_build', '/home/jmancewicz/packman-repo/chk/cuda']:
            output = self.find_in_dir(dirname, 'nvcc')
            if len(output[0]) > 0:
                return os.path.join(os.getcwd(), output[0])
        return 'nvcc'

    @staticmethod
    def find_in_dir(dirname, pattern):
        process = subprocess.Popen(['find', dirname, '-follow', '-name', pattern],
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        output = stdout.decode('utf-8').strip('\n').split('\n')
        return output

    @staticmethod
    def get_source_files():
        process = subprocess.Popen(['git', 'ls-files'], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        # stdout, stderr

        output = stdout.decode('utf-8').split('\n')

        process = subprocess.Popen(['find', 'moc', '-type', 'f'], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        # stdout, stderr

        output += stdout.decode('utf-8').split('\n')

        source_files = set()
        include_dirs = set()
        for file in output:

            if 'rapidjson' in file:
                continue

            if (file.endswith('.h') or file.endswith('.c') or file.endswith('.cpp') or file.endswith('.cu') or file.endswith('.cuh')) and not file.endswith('stdint.h'):
                path = os.path.dirname(file).split(os.sep)
                # include all the parent dirs
                for i in range(1, len(path) + 1):
                    pdir = os.sep.join(path[:i])
                    include_dirs.add(pdir)
                source_files.add(file)

        return source_files, include_dirs

    def add_include_dirs(self, include_dirs):
        paths = ['_build/kit_release/include',
                 '_build/kit_debug/include',
                 '_build/target-deps/rtx_plugins/include',
                 '_build/linux-x86_64/debug/kit/dev/include'
                 '_build/ogn/include',
                 '_build/target-deps',
                 '.',
                 './h',
                 '../h',
                 'build/version',
                 '/usr/include/qt4/Qt',
                 '/usr/include/qt4/QtCore', '/usr/include/qt4/QtGui']
        for path in paths:
            if os.path.exists(path):
                self._print(f'include_directories({path})')

        process = subprocess.Popen(['find', '_build', '-name', 'include', '-follow'],
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        repo_include_dirs = stdout.decode('utf-8').strip('\n').split('\n')

        for d in sorted(repo_include_dirs):
            if d != '':
                self._print(f'include_directories({d})')

        for d in sorted(include_dirs):
            self._print(f'include_directories({d})')

    def include_other(self):
        for other in ['../CMakeCommon.txt', 'CMakeOthers.txt']:
            if os.path.exists(other):
                self._print(f'include({other})')

    def add_exec(self, source_files):
        self.add('executable', self.project, source_files)

    def add_libs_exec(self, source_files):
        libs = dict()
        main_files = []
        for file in source_files:
            lib = file.split('/')[0]

            excluded = ['h', 'SAMPLE', 'needles']
            if lib in excluded:
                continue

            if lib == 'src':
                main_files.append(file)
                continue

            lib = f'lib{lib}'
            if lib not in libs.keys():
                libs[lib] = []
            libs[lib].append(file)

        for lib, files in sorted(libs.items()):
            self.add('library', f'{lib} SHARED', files)

        self.add_exec(main_files)

        names = "\n        ".join(sorted(libs.keys()))
        self._print(f'target_link_libraries({self.project} {names}\n)')

    def write(self):
        self.add_header()

        source_files, include_dirs = self.get_source_files()

        self.add_include_dirs(include_dirs)
        self.include_other()

        self.add_exec(source_files)
        # self.add_libs_exec(source_files)

        self.add_set_priority()

        cmakelists = 'CMakeLists.txt'
        with open(cmakelists, 'w') as fp:
            fp.write(self.text)

    def add_set_priority(self):
        self._print(f'set_property(TARGET {self.project} PROPERTY CUDA_ARCHITECTURES 72)')


project = Project()
project.write()
