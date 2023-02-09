#!/usr/bin/env python3

import glob
import os
import shutil
from sys import platform

VENV_PATH = '../../venv' if os.path.basename(os.getcwd()) == 'kit' else '../venv'

mach = 'linux-x86_64' if platform.startswith('linux') else 'windows-x86_64'


def find_site_packages():
    directory = os.path.realpath(os.getcwd())
    root = os.path.join(directory, VENV_PATH, 'lib')

    paths = glob.glob(f'{root}/python*/site-packages')
    if len(paths) == 1:
        return paths[0]

    if len(paths) > 1:
        print('Too many site-packages')

    if len(paths) == 0:
        print('No site-packages found')

    return None


def find_python():
    candidate = '_build/host-deps/python/python'
    if os.path.exists(candidate) and os.path.isfile(candidate):
        return os.path.realpath(candidate)
    return None


def find_paths():
    cwd = os.path.realpath(os.getcwd())

    paths = []
    roots = [
        f'{cwd}/_build/{mach}/release/kit/exts',
        f'{cwd}/_build/{mach}/release/kit/extscore',
        f'{cwd}/_build/{mach}/release/exts',
        f'{cwd}/_repo/deps/',
        f'{cwd}/_build/{mach}/release/data/Kit/rigging/0.0/exts/3/',
    ]
    for root in roots:
        paths.extend(glob.glob(f'{root}/*'))

    paths.extend([
        f'{cwd}/_build/{mach}/release/kit/plugins/bindings-python',
        f'{cwd}/_build/{mach}/release/kit/kernel/py',
    ])

    return paths


def remove_venv():
    if os.path.exists(VENV_PATH):
        shutil.rmtree(VENV_PATH)


def make_venv(python):
    os.system(f'virtualenv {VENV_PATH} -p {python}')


def make_links(site_packages, paths):
    made_links = []

    def already_linked(dir_name: str):
        for link in made_links:
            if dir_name.startswith(f'{link}/'):
                return True
        return False

    paths = [os.path.realpath(path) for path in paths]
    print("\n".join(paths))

    for src in paths:
        if os.path.exists(src) and os.path.isdir(src):
            inits = glob.glob(f'{src}/**/__init__.py', recursive=True)
            for init in inits:
                src_dir = os.path.dirname(init)
                sub_dir = os.path.relpath(src_dir, src)

                for removable_dir in ('python/', 'pip_prebundle/'):
                    if sub_dir.startswith(removable_dir):
                        l = len(removable_dir)
                        sub_dir = sub_dir[l:]

                # sub_dir = os.path.split(src_dir)[-1]
                dst_dir = os.path.join(site_packages, sub_dir)

                if os.path.exists(dst_dir):
                    continue
                root = os.path.dirname(sub_dir)
                root = os.path.join(site_packages, root)

                if already_linked(src_dir):
                    continue
                made_links.append(src_dir)

                os.makedirs(root, exist_ok=True)

                os.symlink(src_dir, dst_dir)


def get_real_omni_paths(paths):
    def get_real(path):
        if os.path.exists(path):
            omni_path = os.path.join(path, "omni")
            if os.path.exists(omni_path) and os.path.islink(omni_path):
                link = os.readlink(omni_path)

                print(path)
                print(omni_path)
                print(link)
                if link.endswith('/omni'):
                    link = link[:-5]
                print(link)

                return link
        return path
    return [get_real(path) for path in paths]


def main():
    paths = find_paths()

    # paths = get_real_omni_paths(paths)

    if len(paths) == 0:
        print('No paths found to add.')
        return

    python = find_python()
    if python is None:
        print('Can not find python for venv')
        return

    remove_venv()
    make_venv(python)

    site_packages = find_site_packages()
    if site_packages is None:
        print('Can not make links.')
        return

    make_links(site_packages, paths)


if __name__ == '__main__':
    main()
