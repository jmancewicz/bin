#!/usr/bin/env python3
import argparse
import re
from git import Repo
import subprocess


def main(args):
    git_root = subprocess.check_output(['git', 'root']).decode('utf-8').strip()
    repo = Repo(git_root)
    remote = repo.remote().url
    if args.sha is None:
        sha = repo.rev_parse('HEAD').hexsha[:7]
    else:
        sha = args.sha[:7]
    name = re.match(r'.*/(.*)\.git', remote).group(1)

    print("# To clone and checkout:")
    print(f"git clone {remote} {name}-{sha}")
    print(f"cd {name}-{sha}")
    print(f"git checkout debug-{sha} {sha}")
    print("./build.sh")
    print()

    print(f"# Or from your existing repo:")
    print(f"git remote update")
    print(f"git checkout debug-{sha} {sha}")
    print("./build.sh -x")
    print()


def get_args():
    parser = argparse.ArgumentParser(description='Generate repro instructions for a given sha')

    parser.add_argument('sha', type=str, nargs="?", help='sha to checkout')

    parsed_args = parser.parse_args()
    return parsed_args


if __name__ == '__main__':
    args = get_args()
    main(args)
