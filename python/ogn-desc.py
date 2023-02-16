#!/usr/bin/env python3
from termcolor import colored

import argparse
import json


def descs_in_file(file):
    with open(file) as fp:
        data = json.load(fp)
        for node_name, value in data.items():
            for io in ['inputs', 'outputs']:
                for name, desc in value[io].items():
                    if 'description' in desc:
                        description = desc['description']
                        yield node_name, io, name, description


def main(args):
    descriptions = {}

    for file in args.files:
        print(file)
        for node_name, io, name, description in descs_in_file(file):
            if description[0] != description[0].upper():
                print(f'    {node_name}:{io}:{name} {description}')
                print('       ', colored(description, color='yellow'))

            if description[-1] == '.':
                print(f'    {node_name}:{io}:{name} {description}')
                print('       ', colored(description, color='yellow'))

            if name in descriptions.keys():
                if description != descriptions[name]:
                    print(f'    {node_name}:{io}:{name} {description}')
                    print('       ', colored(description, color='red'))
                    print('       ', colored(descriptions[name], color='red'))
                else:
                    print(f'    {node_name}:{io}:{name} {description}')
                    print('       ', colored(description, color='blue'))
                    print('       ', colored(descriptions[name], color='blue'))
            else:
                descriptions[name] = description


def get_args():
    parser = argparse.ArgumentParser(description='Process and compare ogn node descriptions.')
    parser.add_argument('files', nargs="*", help='ogn files')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output.')
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    main(args)
