#!/usr/bin/env python
import sys
import json


def list_inputs(ogn_file_path):
    with open(ogn_file_path) as fp:
        data = json.load(fp)
        for node, value in data.items():
            inputs = value.get("inputs")
            if inputs:
                for key in inputs.keys():
                    print(node, key)


if __name__ == '__main__':
    for file_name in sys.argv[1:]:
        list_inputs(file_name)
