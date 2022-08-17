#!/usr/bin/env python3

from pre_push_check import get_likely_reference_branch, exec_command
import subprocess


def get_files():
    branches = get_likely_reference_branch()
    commits = {}
    comment_map = {}
    for branch in branches:
        sha = branch['sha']
        comment_map[sha] = branch['comment']
        files = exec_command(['git', 'diff', '--name-only', f'{sha}~', sha])
        for file in files:
            if file not in commits.keys():
                commits[file] = []
            commits[file].append(sha)

    for file, shas in commits.items():
        if len(shas) > 1:
            print(file)
            for sha in shas:
                print(f'    {sha} {comment_map[sha]}')
            print()


def main():
    get_files()


if __name__ == '__main__':
    main()
