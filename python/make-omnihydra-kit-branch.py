#!/usr/bin/env python3

import os
import re
import xml.etree.ElementTree as ET


def main():
    kit_ver, sub_ver, sha = get_kit_version_from_deps()
    branch_name = get_branch_name(kit_ver, sub_ver)
    kit_dir = get_kit_dir()
    make_branch(kit_dir, branch_name, sha)


def get_kit_version_from_deps():
    dep_file = 'deps/kit-sdk.packman.xml'
    assert os.path.exists(dep_file)
    tree = ET.parse(dep_file)
    root = tree.getroot()

    version = root[0][0].get('version')
    print(version)

    m = re.match(r'(\d+\.\d+)\+[^.]+\.(\w+)\.(\w+).*', version)
    assert m
    kit_ver, sub_ver, sha = m.groups()
    return kit_ver, sub_ver, sha


def get_branch_name(kit_ver, sub_ver):
    return f'omnihydra.linux.{kit_ver}.{sub_ver}'


def get_kit_dir():
    d = os.getcwd()
    d = d.replace('/work/dev/', '/work/dev/kit-')
    return d


def print_system(cmd):
    print(cmd)
    # return 1 if 'rev-parse' in cmd else 0
    return os.system(cmd)

def make_branch(kit_dir, branch_name, sha):
    import os
    os.chdir(kit_dir)
    if print_system('pwd'):
        return
    if print_system('git remote update'):
        return
    if print_system(f'git rev-parse --quiet {branch_name}') != 0:
        print_system(f'git branch {branch_name} {sha}')
    if print_system(f'git checkout {branch_name}'):
        return
#    if print_system('git apply patch'):
#        return
    if print_system('pwd'):
        return


if __name__ == '__main__':
    main()
