#!/usr/bin/env python3

import glob
import json
import re
from termcolor import colored
import toml

CACHE_PATH = '/home/jmancewicz/.cache/ov/exts'
# LOCAL_PATH = 'source'
LOCAL_PATH = '.'


def main():
    cache_files = get_ext_files(CACHE_PATH)
    local_files = get_ext_files(LOCAL_PATH)
    cache_versions = get_ext_versions(cache_files)
    local_versions = get_ext_versions(local_files)

    check_versions(local_versions, cache_versions)


def check_versions(local_versions_dict, cache_versions_dict):
    for local_ext, local_versions in local_versions_dict.items():

        if len(local_versions) != 1:
            print(f'Bad number of local versions {local_ext} {len(local_versions)}')
            print(local_versions)
        # assert len(local_versions) == 1

        if local_ext in cache_versions_dict.keys():
            for cache_version in cache_versions_dict[local_ext]:
                cmp = compare_version(local_versions[0], cache_version)
                string = f'{local_ext} (local) {local_versions[0]} {cmp} (cache) {cache_version}'
                if cmp == 'lesser':
                    print(colored(string, 'red'))
                if cmp == 'equal':
                    print(colored(string, 'yellow'))
                else:
                    print(colored(string, 'green'))


def compare_version(local_version, cache_version):
    import re
    local_major, local_minor, local_tiny = [int(x) for x in re.findall(r'(\d+)', local_version)]
    cache_major, cache_minor, cache_tiny = [int(x) for x in re.findall(r'(\d+)', cache_version)]

    if cache_major == local_major and cache_minor == local_minor and cache_tiny == local_tiny:
        return 'equal'

    if local_major > cache_major:
        return 'greater'

    if local_minor > cache_minor:
        return 'greater'

    if local_tiny > cache_tiny:
        return 'greater'

    return 'lesser'


def get_ext_files(path):
    files = glob.glob(f'{path}/**/extension.toml', recursive=True)
    return files


def get_ext_versions(files):
    versions = []
    for file in files:
        versions += get_ext_version(file)

    output = dict()
    for ext, version in versions:
        if ext not in output.keys():
            output[ext] = []
        if version not in output[ext]:
            output[ext].append(version)

    return output


def get_ext_version(file_path):
    output = []
    try:
        d = toml.load(file_path)
    except toml.decoder.TomlDecodeError as e:
        # print(f'Toml decoder error {file_path}')
        raise e

    if 'package' not in d.keys() or 'version' not in d['package']:
        # print(f'No version {file_path}')
        version = '__unknown__'
    else:
        version = d['package']['version']

    print(file_path)
    path = file_path.split('/')
    ext_dir = path[-3]
    ext = re.sub(r'-\d.*', '', ext_dir)
    return [(ext, version)]


if __name__ == '__main__':
    main()
