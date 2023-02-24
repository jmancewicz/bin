#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK

from typing import List
import argparse
import argcomplete
import subprocess
import glob
import os
import xml.etree.cElementTree as et


def get_kit_path(kit: str) -> str:
    return f'/work/dev/{kit[0]}/kit'


def main(args):
    try:
        git_root = subprocess.check_output(['git', 'root']).decode('utf-8').strip()
    except subprocess.CalledProcessError:
        return

    deps = glob.glob(f'{git_root}/deps/kit-sdk*.xml')
    user_deps = glob.glob(f'{git_root}/deps/*.user') + glob.glob(f'{git_root}/*/deps/*.user')

    if args.list:
        for dep in user_deps:
            print(dep)

    if args.show:
        for dep in user_deps:
            print(f"=== {dep} ===")
            tree = et.parse(dep)
            root = tree.getroot()
            et.indent(root)
            text = et.tostring(root, encoding='unicode')
            print(text)
            
    if args.delete:
        for dep in user_deps:
            print(f'deleting {dep}')
            os.remove(dep)

    if args.add:
        kit_path = get_kit_path(args.add)
        if not os.path.exists(kit_path):
            print(f'kit {kit_path} not found')
            return

        if len(deps) == 0:
            print('no deps found')
            return
        dep = deps[0]

        tree = et.parse(dep)
        root = tree.getroot()

        dependency = root.find('dependency')
        if dependency is None:
            print('no dependency tag found')
            return

        package = dependency.find('package')
        if package is not None:
            dependency.remove(package)

        source = et.Element('source')
        source.set("path", f"{kit_path}/_build/${{platform}}/${{config}}")

        dependency.append(source)

        et.indent(root)
        text = et.tostring(root, encoding='unicode')
        with open(dep + '.user', 'w') as fp:
            fp.write(text + '\n')


def get_kits() -> List[str]:
    kits = glob.glob('/work/dev/*/kit')
    kits = list(map(lambda x: os.path.basename(os.path.dirname(x)), kits))
    return kits


def get_parser_args():
    kits = get_kits()

    parser = argparse.ArgumentParser(description='interface with deps files')
    parser.add_argument('-l', '--list', action='store_true', help='list all deps')
    parser.add_argument('-s', '--show', action='store_true', help='show all deps')
    parser.add_argument('--delete', action='store_true', help='delete kit-sdk user deps')
    parser.add_argument('--add', type=str, nargs=1, choices=kits,
                        help='add kit-sdk user deps')

    argcomplete.autocomplete(parser)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    the_args = get_parser_args()
    main(the_args)
