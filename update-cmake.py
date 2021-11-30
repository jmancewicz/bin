#!/usr/bin/env python3

import glob
import os
import subprocess
import sys

if 'linux' in sys.platform:
    NVCC = os.path.join(os.getcwd(), '_build/target-deps/cuda/bin/nvcc')
    BUILD_SCRIPT = 'build.sh'
else:
    NVCC = os.path.join(os.getcwd(), '_build/target-deps/cuda/bin/nvcc.exe')
    BUILD_SCRIPT = 'build.bat'


class Project:
    def __init__(self):
        self.text = ''
        self.project = os.getcwd().split(os.path.sep)[-1]
        print(self.project)

    def write(self):
        self.add_header()

        source_files, include_dirs = self.get_source_files()

        self.add_include_dirs(include_dirs)

        self.add_executable(source_files)

        self.add_set_property()

        self.add_build()

        with open('CMakeLists.txt', 'w') as fp:
            fp.write(self.text)

    def add_header(self):
        self.add_line(f'set(CMAKE_CUDA_COMPILER {NVCC})')
        self.add_line()
        self.add_line('cmake_minimum_required(VERSION 3.15)')
        self.add_line(f'project({self.project} CUDA CXX)')
        self.add_line()
        self.add_line('set(CMAKE_CXX_STANDARD 14)')
        self.add_line('set(CMAKE_CUDA_STANDARD 14)')
        self.add_line()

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
        output = subprocess.getoutput('git ls-files *.h *.cpp *.cuh *.cu').split('\n')

        source_files = set()
        include_dirs = set()
        for file in output:

            path = os.path.dirname(file).split(os.sep)
            # include all the parent dirs
            for i in range(1, len(path) + 1):
                pdir = os.sep.join(path[:i])
                include_dirs.add(pdir)
            source_files.add(file)

        return source_files, []
        return source_files, include_dirs

    def add_include_dirs(self, include_dirs):
        # paths = ['_build/kit_release/include',
        #          '_build/kit_debug/include',
        #          '_build/target-deps/rtx_plugins/include',
        #          '_build/linux-x86_64/debug/kit/dev/include'
        #          '_build/ogn/include',
        #          '_build/target-deps']
        paths = [
            'source/pch',
            '_build/target-deps',
        ]
        for path in paths:
            if os.path.exists(path):
                self.add_line(f'include_directories({path})')

        repo_include_dirs = glob.glob('_build/**/include', recursive=True)
        for d in sorted(repo_include_dirs):
            self.add_line(f'include_directories({d})')

        for d in sorted(include_dirs):
            self.add_line(f'include_directories({d})')

    def add_executable(self, source_files):
        self.add_files('executable', self.project, source_files)

    def add_set_property(self):
        self.add_line(f'set_property(TARGET {self.project} PROPERTY CUDA_ARCHITECTURES 72)')

    def add_build(self):
        self.add_line('set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror=conversion")')
        self.add_line('add_custom_command (OUTPUT build.dummy')
        self.add_line(f'                    COMMAND ${{CMAKE_CURRENT_SOURCE_DIR}}/{BUILD_SCRIPT}')
        self.add_line('                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/)')
        self.add_line()
        self.add_line('add_custom_target(')
        self.add_line('    Build_App ALL')
        self.add_line('    DEPENDS build.dummy')
        self.add_line(')')

    def add_files(self, kind, name, files):
        self.add_line()
        self.add_line(f'add_{kind}({name}')

        for file in sorted(files):
            self.add_line(f'        {file}')

        self.add_line(')')

    def add_line(self, s=''):
        self.text += s + '\n'
        # print(s)


if __name__ == '__main__':
    project = Project()
    project.write()
