#!/usr/bin/env python3

import sys
import glob
import re
import os
import shutil
import argparse
import subprocess


def in_git(file_name):
    return subprocess.check_output(['git', 'ls-files', file_name]).decode().strip('\n') == file_name


def git_move(old_name, new_name):
    return subprocess.check_output(['git', 'mv', old_name, new_name])


def cped(source_pattern, target_pattern, move, force, recursive, dry_run):
    source_glob = source_pattern.replace('=', '*')
    if recursive:
        source_glob = f'**/{source_glob}'
    source_files = glob.glob(source_glob, recursive=recursive)
    source_regex = re.sub(r'([^=]+)', r'\1', source_pattern)
    source_regex = source_regex.replace('=', '(.*)')
    target_match = re.findall(r'(=)', target_pattern)

    target_regex = re.sub(r'([^=]+)', r'\1', target_pattern)
    for i in range(len(target_match)):
        target_regex = target_regex.replace('=', rf'\{i + 1}', 1)

    if len(target_match) == 0:
        print("failed to parse target pattern")
        return

    for source_file in source_files:
        # is_in_git = in_git(source_file)
        is_in_git = False
        dirname = os.path.dirname(source_file)
        filename = os.path.basename(source_file)
        target_file = re.sub(source_regex, target_regex, filename)

        if filename != target_file:
            target_file = os.path.join(dirname, target_file)
            if os.path.exists(target_file) and not force:
                print(f'{target_file} exists.')
            else:
                if move:
                    if is_in_git:
                        print(f'git mv {source_file} {target_file}')
                        if not dry_run:
                            git_move(source_file, target_file)
                    else:
                        print(f'mv {source_file} {target_file}')
                        if not dry_run:
                            shutil.move(source_file, target_file)
                else:
                    print(f'cp {source_file} {target_file}')
                    if not dry_run:
                        shutil.copyfile(source_file, target_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='move of copy files by pattern.')
    parser.add_argument('patterns', type=str, nargs=2, help='input and output patterns')
    # parser.add_argument('-m', '--move', action='store_true', help='Mesh path')
    parser.add_argument('-f', '--force', action='store_true', default=False, help='Force')
    parser.add_argument('-n', '--dry-run', action='store_true', default=False, help='Dry run')
    parser.add_argument('-r', '--recursive', action='store_true', default=False, help='Recursive')

    args = parser.parse_args()

    move = os.path.basename(sys.argv[0]) == 'mved'
    cped(args.patterns[0], args.patterns[1], move, args.force, args.recursive, args.dry_run)
