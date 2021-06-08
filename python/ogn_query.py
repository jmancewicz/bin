#!/usr/bin/env python3

import argparse
import json

parser = argparse.ArgumentParser(description='get signatures from ogn file')
parser.add_argument('ogn_files', type=str, nargs='*', help='ogn files')
parser.add_argument('-g', '--gpu', action='store_true', help='add _gpu to types')
args = parser.parse_args()

META_DATA_KEY = 'metadata'


def print_keys(ogn_file, tree):
    if type(tree) == dict:
        if META_DATA_KEY in tree.keys():
            print(ogn_file, tree[META_DATA_KEY])
        for key in tree.keys():
            print_keys(ogn_file, tree[key])


def print_meta_data_keys(ogn_file):
    with open(ogn_file) as fp:
        tree = json.load(fp)
        print_keys(ogn_file, tree)


def main():
    for ogn_file in args.ogn_files:
        print_meta_data_keys(ogn_file)


main()
