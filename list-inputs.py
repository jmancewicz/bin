#!/usr/bin/env python
import sys
import json


def list_inputs(ogn_file_path):
    with open(ogn_file_path) as fp:
        data = json.load(fp)
        for node, value in data.items():
            for section in ['inputs', 'outputs']:
                items = value.get(section)
                if items:
                    for item in items.keys():
                        # print(node, f"{section}.{item}")
                        print(f"{section}.{item}")


if __name__ == '__main__':
    for file_name in sys.argv[1:]:
        list_inputs(file_name)
