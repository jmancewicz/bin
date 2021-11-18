#!/usr/bin/env python3
import shutil
import os


def purge(repo_dir, build_dirs):
    real_paths = get_links_as_real_paths_for(build_dirs)
    repo_paths = get_dirs(repo_dir)
    filtered_paths = get_filtered_paths(repo_paths, real_paths)

    df0 = df()
    for path in filtered_paths:
        print(f'Delete {path}')
        rmdir(path)
    df1 = df()

    print_df_diff(df0, df1)


def print_df_diff(df0, df1):
    total_gb = df1.total / 1024 ** 3
    diff_gb = (df0.used - df1.used) / 1024 ** 3
    used_gb = df1.used / 1024 ** 3
    free_gb = df1.free / 1024 ** 3
    print(f'Total {total_gb:.2f} GB, Diff {diff_gb:.2f} GB, Used {used_gb:.2f} GB, '
          f'Free {free_gb:.2f} GB')


def df():
    stat = shutil.disk_usage('.')
    return stat


def rmdir(path):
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
    filtered_paths = []
    for repo_path in repo_paths:
        if not dir_is_used(repo_path, real_paths):
            filtered_paths.append(repo_path)
    return filtered_paths


def dir_is_used(dir_name, real_paths):
    for real_path in real_paths:
        if real_path.startswith(dir_name):
            return True
    return False


def get_dirs(dir_name):
    paths = []
    for name in os.listdir(dir_name):
        path = os.path.join(dir_name, name)
        if os.path.isdir(path):
            for sub_name in os.listdir(path):
                sub_path = os.path.join(path, sub_name)
                if os.path.isdir(sub_path):
                    paths.append(sub_path)

    return sorted(paths)


def get_links_as_real_paths_for(build_dirs):
    real_paths = []
    for build_dir in build_dirs:
        real_paths += get_links_as_real_paths(build_dir)
    return sorted(real_paths)


def get_links_as_real_paths(dir_name):
    real_paths = []
    for root, d_names, f_names in os.walk(dir_name):
        for d_name in d_names:
            d_path = os.path.join(root, d_name)
            if os.path.islink(d_path):
                real_path = os.path.realpath(d_path)
                real_paths.append(real_path)
    return real_paths


def main():
    build_dirs = [
        '/home/jmancewicz/dev/animation-tools/_build/',
        '/home/jmancewicz/dev/animation-tools/_repo/',
        '/home/jmancewicz/dev/Graphene/kit/_build/',
        '/home/jmancewicz/dev/Graphene/kit/_repo/',
        '/home/jmancewicz/dev/kit/kit/_build/',
        '/home/jmancewicz/dev/kit/kit/_repo/',
        '/home/jmancewicz/dev/particle-system/_build/',
        '/home/jmancewicz/dev/particle-system/_repo/',
    ]
    repo_dir = '/home/jmancewicz/packman-repo/chk'
    purge(repo_dir, build_dirs)


main()
