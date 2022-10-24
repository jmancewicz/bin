#!/usr/bin/env python3

"""Copy the mesh attributes from one usda file to another"""

import argparse
import re


def get_parser_args():
    parser = argparse.ArgumentParser(description='Copy mesh attributes from source usda file to '
                                                 'destination and write to output')
    parser.add_argument('source', type=str, nargs=1, help='source usda file')
    parser.add_argument('destination', type=str, nargs=1, help='destination usda file')
    parser.add_argument('output', type=str, nargs=1, help='output usda file')
    args = parser.parse_args()
    return args


def main():
    args = get_parser_args()
    source = args.source[0]
    destination = args.destination[0]
    output = args.output[0]

    attrs = {
        'faceVertexCounts': None,
        'faceVertexIndices': None,
        'points': None
    }

    with open(source) as fp:
        for line in fp.readlines():
            m = re.match(r'^.*\b(\S+) = .*', line)
            if m:
                name = m.group(1)
                if name in attrs.keys():
                    print('Found', m.group(1))
                    attrs[name] = line

    output_lines = []
    with open(destination) as fp:
        for line in fp.readlines():
            m = re.match(r'^.*\b(\S+) = .*', line)
            if m:
                name = m.group(1)
                if name in attrs.keys():
                    print('Found', m.group(1))
                    line = attrs[name]
            output_lines.append(line)

    with open(output, 'w') as fp:
        fp.writelines(output_lines)


if __name__ == '__main__':
    main()
