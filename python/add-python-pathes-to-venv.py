import glob
import os


def find_activate():
    directory = os.path.realpath(os.getcwd())
    while len(directory) > 1:
        path = os.path.join(directory, 'venv', 'bin', 'activate')
        if os.path.exists(path):
            return path
        directory = os.path.dirname(directory)
    return None


def find_python():
    candidate = 'kit/_build/host-deps/python/python'
    if os.path.exists(candidate) and os.path.isfile(candidate):
        return candidate
    return None


def find_paths():
    cwd = os.path.realpath(os.getcwd())

    paths = []
    paths.extend([
        f'{cwd}/_build/linux-x86_64/release/kit/plugins/bindings-python',
    ])

    paths.extend([
        '/home/jmancewicz/packman-repo/packman-common/6.42',
        '/usr/local/lib/python',
        '/home/jmancewicz/packman-repo/python/3.7.13-nv1-linux-x86_64/lib/python37.zip',
        '/home/jmancewicz/packman-repo/python/3.7.13-nv1-linux-x86_64/lib/python3.7',
        '/home/jmancewicz/packman-repo/python/3.7.13-nv1-linux-x86_64/lib/python3.7/lib-dynload',
        '/home/jmancewicz/packman-repo/python/3.7.13-nv1-linux-x86_64/lib/python3.7/site-packages'
    ])

    roots = [
        f'{cwd}/_build/linux-x86_64/release/kit/exts',
        f'{cwd}/_build/linux-x86_64/release/kit/extscore',
        f'{cwd}/_build/linux-x86_64/release/exts',
    ]
    for root in roots:
        paths.extend(glob.glob(f'{root}/*'))


    return paths


def add_paths_to_venv(activate, paths):
    python_paths = ':'.join(paths)
    with open(activate, 'a') as fp:
        fp.write(f'export PYTHONPATH={python_paths}\n\n')


def main():
    activate = find_activate()
    if activate is None:
        print('No venv found in ancestors.')
        return
    paths = find_paths()
    if len(paths) == 0:
        print('No paths found to add.')
        return

    add_paths_to_venv(activate, paths)


if __name__ == '__main__':
    main()
