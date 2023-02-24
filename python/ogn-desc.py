#!/usr/bin/env python3
from prettytable import PrettyTable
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
                        attr_type = desc['type']
                        yield node_name, io, name, description, attr_type


def nodes_in_file(file):
    with open(file) as fp:
        data = json.load(fp)
        for node_name, node_data in data.items():
            yield node_name, node_data


def descs_in_node(node_data):
    for io in ['inputs', 'outputs']:
        for name, desc in node_data[io].items():
            if 'description' in desc:
                description = desc['description']
                attr_type = desc['type']
                yield f"{io}:{name}", description, attr_type


def verify(args):
    descriptions = {}

    for file in args.files:
        print(file)
        for node_name, io, name, description, attr_type in descs_in_file(file):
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


def print_list(args):
    for file in args.files:
        print(file)
        for node_name, node_data in nodes_in_file(file):
            print(f'    {node_name}')
            for name, description, attr_type in descs_in_node(node_data):
                print(f'        {name} {description}')


def print_attributes(args):
    for file in args.files:
        print(file)
        for node_name, node_data in nodes_in_file(file):
            print(f'    {node_name}')
            for name, description, attr_type in descs_in_node(node_data):
                print(f'{name}')


def print_initialize(args):
    for file in args.files:
        print(file)
        print('    static void initialize(const GraphContextObj& context, const NodeObj& nodeObj)')
        print('    {')
        print('        pxr::UsdPrim prim = getUsdPrimFromNode(context, nodeObj);')
        print('        if (!prim.IsValid())')
        print('            return;')
        print('        TfTokenVector order;')
        for node_name, node_data in nodes_in_file(file):
            for name, description, attr_type in descs_in_node(node_data):
                if attr_type != "execution":
                    print(f'        order.emplace_back("{name}");')
        print()
        print('        prim.SetPropertyOrder(order);')
        print('    }')


def print_table(args):
    big_table = PrettyTable(['Attribute', 'Description'], )
    big_table.align['Attribute'] = 'r'
    big_table.align['Description'] = 'l'

    from prettytable import MARKDOWN
    big_table.set_style(MARKDOWN)

    big_descs = {}

    for file in args.files:
        table = PrettyTable(['Attribute', 'Description'], )
        table.align['Attribute'] = 'r'
        table.align['Description'] = 'l'
        for node_name, io, name, description, attr_type in descs_in_file(file):
            full_name = f'{io}:{name}'
            table.add_row([full_name, description])

            if full_name in big_descs.keys() and description in big_descs[full_name]:
                continue
            big_table.add_row([full_name, description])
            if full_name not in big_descs.keys():
                big_descs[full_name] = []
            big_descs[full_name].append(description)

        print(node_name)
        print(table)
        print()
    print("All nodes")
    print(big_table)
    print()


def get_args():
    parser = argparse.ArgumentParser(description='Process and compare ogn node descriptions')
    parser.add_argument('files', nargs="*", help='ogn files')
    parser.add_argument('-v', '--verify', action='store_true', help='Verify descriptions')
    parser.add_argument('-t', '--table', action='store_true', help='Print table')
    parser.add_argument('-l', '--list', action='store_true', help='list descriptions')
    parser.add_argument('-a', '--attributes', action='store_true', help='list attributes')
    parser.add_argument('-i', '--initialize', action='store_true', help='print initialize code')
    parser.add_argument('-T', '--test', action='store_true', help='run everything')
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()

    if args.table or args.test:
        print_table(args)
    if args.list or args.test:
        print_list(args)
    if args.attributes or args.test:
        print_attributes(args)
    if args.initialize or args.test:
        print_initialize(args)
    if args.verify or args.test:
        verify(args)
