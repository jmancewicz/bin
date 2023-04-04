#!/usr/bin/env python3

import argparse
import os.path

import argcomplete
import re
import glob
import numpy as np


def execute(command, args):
    print(f"execute: {command}")
    if not args.dry_run:
        os.system(command)


def build(args):
    target = 'debug' if args.debug else 'release'
    exts = glob.glob('source/extensions/*')
    for ext in exts:
        ext_name = os.path.basename(ext)
        so_files = glob.glob(f'_build/linux-x86_64/{target}/exts/{ext_name}/bin'
                             f'/lib{ext_name}.plugin.so')
        if len(so_files) == 0:
            continue
        so_time = np.min([os.path.getmtime(f) for f in so_files])

        cpp_files = glob.glob(f'{ext}/**/*.cpp', recursive=True)
        h_files = glob.glob(f'{ext}/**/*.h', recursive=True)
        source_time = np.max([os.path.getmtime(f) for f in cpp_files + h_files])

        if so_time < source_time:
            print(f'need to build {ext}')
            execute(f"(cd ./_compiler/gmake2/{ext_name}.plugin;"
                    f" time env config={target}_x86_64 make -j64 )", args)

        if args.debug:
            for so_file in so_files:
                release = so_file.replace('debug', 'release')
                execute(f"cp {so_file} {release}")


def run(args):
    shell_file = get_run_script_files()
    kit, app = get_kit_and_app(shell_file)
    print(kit, app)
    os.system(f"{kit} {app} --exec ~/bin/open_last.py")


def get_kit_and_app(shell_file):
    dir_name = os.path.dirname(shell_file)
    with open(shell_file) as fp:
        for line in fp:
            m = re.match(r'^.*"\$SCRIPT_DIR/+([^"]+)" "\$SCRIPT_DIR/+([^"]+)".*', line)
            if m:
                return f"{dir_name}/{m.group(1)}", f"{dir_name}/{m.group(2)}"
    assert False


def get_run_script_files():
    files = glob.glob('run*.sh')
    shell_file = None
    for file in files:
        with open(file) as fp:
            for line in fp:
                m = re.match(r'^.*(_build/linux-x86_64/release/.*\.sh).*', line)
                if m:
                    if shell_file is not None:
                        print(f"{shell_file} {m.group(1)}")
                        exit()
                    shell_file = m.group(1)
    return shell_file


def get_args():
    parser = argparse.ArgumentParser(description='interface with jira')
    parser.add_argument('-d', '--debug', action='store_true')
    parser.add_argument('-n', '--dry-run', action='store_true')
    argcomplete.autocomplete(parser)
    parsed_args = parser.parse_args()
    return parsed_args


def main():
    args = get_args()
    build(args)
    run(args)


if __name__ == '__main__':
    main()
