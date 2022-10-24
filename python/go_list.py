#!/usr/bin/env python3
import glob
import os
import json

TEST_PATH = "source/extensions/*"


def get_paths(tree: dict):
    a = []
    for k, v in tree.items():
        paths = get_paths(v)
        print(paths)
        a.append(k)
    return a


def prune(tree: dict):
    to_remove = []
    for k, v in tree.items():
        prune(v)
        print(len(v.keys()))
        if len(v.keys()) == 0:
            print(f'Remove {k}')
            to_remove.append(k)
    print(f'to_remove {to_remove}')
    if len(to_remove) == 1:
        for k in to_remove:
            print(f'POP {k}')
            print(json.dumps(tree, indent=4))
            tree.pop(k)


def build(tree: dict, mapping: dict):
    to_remove = []
    for k, v in tree.items():
        prune(v)
        print(len(v.keys()))
        if len(v.keys()) == 0:
            print(f'Remove {k}')
            to_remove.append(k)
    print(f'to_remove {to_remove}')
    if len(to_remove) == 1:
        for k in to_remove:
            print(f'POP {k}')
            print(json.dumps(tree, indent=4))
            tree.pop(k)


def get_dirs():
    tests = glob.glob(TEST_PATH)
    tests = [os.path.basename(test) for test in tests]

    # sort in reverse order of parts
    tests = ['.'.join(test.split('.')[::-1]) for test in tests]
    tests = sorted(tests)

    tree = {}
    for test in tests:
        bits = test.split('.')
        branch = tree
        for bit in bits:
            if bit not in branch.keys():
                branch[bit] = {}
            branch = branch[bit]

    print(json.dumps(tree, indent=4))

    # print(get_paths({'shared': tree.get('shared')}))
    prune({'shared': tree.get('shared'), 'tools': tree.get('tools')})
    # print(json.dumps({'shared': tree.get('shared'), 'tools': tree.get('tools')}, indent=4))
    return ''


if __name__ == '__main__':
    print('\n'.join(sorted(get_dirs())))
