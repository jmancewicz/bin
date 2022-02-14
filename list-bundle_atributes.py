#!/usr/bin/env python3
import json
import sys


def list_bundle_attributes(file):
    with open(file) as fp:
        data = json.load(fp)
        for node in data.keys():
            for key in ['inputs', 'output']:
                if key in data[node].keys():
                    for attr in data[node][key].keys():
                        if data[node][key][attr]['type'] == 'bundle':
                            if ('metadata' in data[node][key][attr] and
                                    'attrs' in data[node][key][attr]['metadata']):
                                for a in data[node][key][attr]['metadata']['attrs']:
                                    print(f'{node}.{key}.{attr}.{a}')


def main():
    for file in sys.argv[1:]:
        list_bundle_attributes(file)


main()
