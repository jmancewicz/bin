#!/usr/bin/env python3

import json
import glob
import os.path
import subprocess
from typing import Dict


def get_config_files():
    files = glob.glob('_build/linux-x86_64/*/data/Kit/*/*/user.config.json')
    return files


def read_config(config_file) -> Dict:
    with open(config_file) as fp:
        d = json.load(fp)
        return d


def write_config(config_file, config):
    with open(config_file, 'w') as fp:
        text = json.dumps(config, indent=4)
        fp.write(text)
        # print(text)


def get_last_saved_file(path, partial_name):
    args = fr"find {path} -name {partial_name}\*.usda -or -name {partial_name}\*.usd | xargs ls \
    -1t | xargs realpath"

    process = subprocess.Popen(args, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = process.communicate()
    file = out.decode().split("\n")[:-1]
    return file


def get_augmentation(usd_files):
    if len(usd_files) == 0:
        return {}

    directory = os.path.dirname(usd_files[0])
    d = {
        'persistent': {
            'app': {
                'file_importer': {
                    'directory': directory
                },
                'file': {
                    'recentFiles': usd_files
                }
            }
        }
    }
    return d


def merge(x, y):
    for key in y.keys():
        y_type = type(y[key])
        if key not in x.keys():
            x[key] = y_type()

        if y_type == dict:
            merge(x[key], y[key])
        elif y_type == list:
            x[key] += y[key]
        elif y_type == str:
            x[key] = y[key]
        else:
            print(f'Unhandled type {y_type}')


def main():
    usd_files = get_last_saved_file('source/extensions/', r'\*_test')
    print(usd_files)
    augmentation = get_augmentation(usd_files)
    print(augmentation)
    config_files = get_config_files()
    print(config_files)
    for config_file in config_files:
        config = read_config(config_file)
        print(config)
        merge(config, augmentation)

        # write_config(config_file, config)
        write_config('tmp.json', config)
        # write_config('tmp.json', new_config)


if __name__ == '__main__':
    main()
