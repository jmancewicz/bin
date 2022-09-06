#!/usr/bin/env python3
import shutil
import os
import glob
import argparse
import math


def purge(repo_dir, build_dirs, dry_run):
    real_paths = get_links_as_real_paths_for(build_dirs)
    repo_paths = get_dirs(repo_dir)
    filtered_paths = get_filtered_paths(repo_paths, real_paths)

    df0 = df(repo_dir)
    for path in filtered_paths:
        print(f'Delete {path}')
        if not dry_run:
            rmdir(path)
    df1 = df(repo_dir)

    print_df_diff(df0, df1)


def print_df_diff(df0, df1):
    total_gb = df1.total / 1024 ** 3
    diff_gb = (df0.used - df1.used) / 1024 ** 3
    used_gb = df1.used / 1024 ** 3
    free_gb = df1.free / 1024 ** 3
    used_percent = round(df1.used / df1.total * 100)
    print(
        f'Total {total_gb:.2f} GB, Diff {diff_gb:.2f} GB, Used {used_gb:.2f} GB {used_percent}%, Free {free_gb:.2f} GB')


def df(repo_dir):
    stat = shutil.disk_usage(repo_dir)
    return stat


def rmdir(path):
    # return
    for root, dirs, files in os.walk(path, topdown=False):
        for name in files:
            os.remove(os.path.join(root, name))
        for name in dirs:
            d_path = os.path.join(root, name)
            if os.path.islink(d_path):
                os.remove(d_path)
            else:
                os.rmdir(d_path)
    os.rmdir(path)


def get_filtered_paths(repo_paths, real_paths):
    return [repo_path for repo_path in repo_paths if not dir_is_used(repo_path, real_paths)]


def dir_is_used(dir_name, real_paths):
    for real_path in real_paths:
        if real_path.startswith(dir_name):
            return True
    return False


def get_dirs(dir_name):
    paths = glob.glob(f'{dir_name}/*/*')
    paths = list(filter(lambda x: os.path.isdir(x), paths))
    return sorted(paths)


def get_links_as_real_paths_for(build_dirs):
    real_paths = []
    for build_dir in build_dirs:
        for glob_dir in glob.glob(build_dir):
            real_paths += get_links_as_real_paths(glob_dir)
    return sorted(real_paths)


def get_links_as_real_paths(dir_name):
    real_paths = []
    for root, dirs, files in os.walk(dir_name, topdown=True):
        for name in dirs:
            path = os.path.join(root, name)
            if os.path.islink(path=path):
                real_path = os.path.realpath(path)
                real_paths.append(real_path)

    for root, d_names, f_names in os.walk(dir_name):
        for d_name in d_names:
            d_path = os.path.join(root, d_name)
            if os.path.islink(d_path):
                real_path = os.path.realpath(d_path)
                real_paths.append(real_path)
    return real_paths


def get_args():
    parser = argparse.ArgumentParser(description='Remove unlinked packman dirs')
    parser.add_argument('-n', '--dry-run', action='store_true', help='dry run')
    args = parser.parse_args()
    return args


def main():
    args = get_args()

    build_dirs = [
        '/work/dev/*/_build/',
        '/work/dev/*/_repo/',
        '/work/dev/*/*/_build/',
        '/work/dev/*/*/_repo/',
    ]
    repo_dir = '/home/jmancewicz/packman-repo/chk'
    purge(repo_dir, build_dirs, True)
    # purge(repo_dir, build_dirs, args.dry_run)


main()
