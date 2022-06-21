import glob
import os
import shutil


def find_activate():
    directory = os.path.realpath(os.getcwd())
    path = os.path.join(directory, 'venv', 'bin', 'activate')
    if os.path.exists(path):
        return path
    return None


def find_site_packages():
    directory = os.path.realpath(os.getcwd())
    root = os.path.join(directory, 'venv', 'lib')

    paths = glob.glob(f'{root}/python*/site-packages')
    if len(paths) == 1:
        return paths[0]

    if len(paths) > 1:
        print('Too name site-packages')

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
    paths.extend([
        f'{cwd}/_build/linux-x86_64/release/kit/plugins/bindings-python',
    ])

    roots = [
        f'{cwd}/_build/linux-x86_64/release/kit/exts',
        f'{cwd}/_build/linux-x86_64/release/kit/extscore',
        f'{cwd}/_build/linux-x86_64/release/exts',
    ]
    for root in roots:
        paths.extend(glob.glob(f'{root}/*'))

    return paths


def remove_venv():
    path = './venv'
    if os.path.exists(path):
        shutil.rmtree(path)


def make_venv(python):
    path = './venv'
    os.system(f'virtualenv {path} -p {python}')


def add_paths_to_venv(activate, paths):
    python_paths = ':'.join(paths)
    with open(activate, 'a') as fp:
        print(f'Adding paths to {activate}')
        fp.write(f'export PYTHONPATH={python_paths}\n\n')


def make_links(site_packages, paths):
    dirs = []
    for src in paths:
        if os.path.exists(src) and os.path.isdir(src):
            basename = os.path.basename(src)
            dst = os.path.join(site_packages, basename)
            if not os.path.exists(dst):
                os.symlink(src, dst)

    # for path in paths:
    #     for src in glob.glob(f'{path}/*'):
    #         if os.path.exists(src) and os.path.isdir(src):
    #             basename = os.path.basename(src)
    #             dst = os.path.join(site_packages, basename)
    #             print(src, dst)


def main():
    paths = find_paths()
    if len(paths) == 0:
        print('No paths found to add.')
        return

    python = find_python()
    if python is None:
        print('Can not find python for venv')
        return

    remove_venv()
    make_venv(python)

    activate = find_activate()
    if activate is None:
        print('No venv found in current directory.')
        return

    add_paths_to_venv(activate, paths)

    site_packages = find_site_packages()
    if site_packages is None:
        print('Can not make links.')
        return

    make_links(site_packages, paths)


if __name__ == '__main__':
    main()
