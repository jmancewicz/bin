#!/usr/bin/env python3

import argparse
import json

parser = argparse.ArgumentParser(description='get signatures from ogn file')
parser.add_argument('ogn_files', type=str, nargs='*', help='ogn files')
parser.add_argument('-g', '--gpu', action='store_true', help='add _gpu to types')
parser.add_argument('-c', '--call', action='store_true', help='write the call')
parser.add_argument('-cg', '--call-gpu', action='store_true', help='write the call with gpu')
parser.add_argument('-cc', '--call-cpu', action='store_true', help='write the call with cpu')
parser.add_argument('-cv', '--call-vars', action='store_true', help='write the call with '
                                                                    'vars')
args = parser.parse_args()


def main():
    for ogn_file in args.ogn_files:
        signature = get_signatures_from(ogn_file, args.gpu, args.call, args.call_cpu,
                                        args.call_gpu, args.call_vars)
        print(ogn_file)
        print(signature)


def get_signatures_from(ogn_file, add_gpu, call, call_cpu, call_gpu, call_vars):
    db = get_db(ogn_file)

    used = set()
    parameters = []
    namespaces = ['inputs', 'state', 'outputs']
    signature = ''
    for key in db.keys():
        keys = db[key].keys()
        for namespace in namespaces:
            if namespace in keys:
                for var in sorted(db[key][namespace].keys()):
                    is_array = 'type' in db[key][namespace][var].keys() and db[key][namespace][
                        var]['type'].endswith('[]')

                    assert 'type' in db[key][namespace][var].keys()
                    var_type = get_var_type(namespace, db[key][namespace][var]['type'])

                    parameters.append(get_parameter_statements(add_gpu, call, call_cpu, call_gpu,
                                                               call_vars, namespace, used, var,
                                                               var_type, is_array))
                    used.add(var)

        # parameters = sorted(parameters, key=lambda x: x[0])
        parameters = [item for sublist in parameters for item in sublist]
        if call_vars:
            parameters = [p.split(':')[1] for p in parameters]

        prefix = f'extern "C" void {key}('
        postfix = ');\n'
        indent = ' ' * len(prefix)
        signature += prefix + f',\n{indent}'.join(parameters) + postfix
    return signature


def get_var_type(namespace, var_type):
    type_map = {
        'int': 'int',
        'float': 'float',
        'bool': 'bool',
        'float[3]': 'GfVec3f',
        'pointf[3]': 'GfVec3f',
        'int[3]': 'GfVec3i',
        'matrixd[4]': 'GfMatrix4d',
    }

    print(var_type)
    is_array = var_type.endswith('[]')
    if is_array:
        var_type = var_type[:-2]
    print(var_type)
    assert var_type in type_map.keys()

    type_name = type_map[var_type]
    if is_array:
        array = 'const_array' if namespace == 'inputs' else 'array'
        type_name = f'{array}<{type_name}>&'
    else:
        type_name = f'{type_name}&'

    return type_name


def get_parameter_statements(add_gpu, call, call_cpu, call_gpu, call_vars, namespace, used, var,
                             var_type, is_array):
    is_array = False

    parameters = []
    variable = f'{namespace}{capitalize(var)}' if var in used else var
    if call_vars:
        parameters.append(f'{namespace}:{variable}')
        if is_array:
            parameters.append(f'{namespace}:{variable}Count')
    elif call or call_cpu or call_gpu:
        if call_cpu:
            suffix = '.cpu()' + ('.data()' if is_array else '')
        elif call_gpu:
            suffix = '.gpu()'
        else:
            suffix = '()'
        parameters.append(f'db.{namespace}.{var}{suffix}')
        if is_array:
            parameters.append(f'db.{namespace}.{var}.size()')
    else:
        suffix = '_t_gpu' if add_gpu else '_t'
        # parameters.append(f'{namespace}::{var}{suffix} {variable}')
        parameters.append(f'{var_type} {variable}')
        if is_array:
            parameters.append(f'size_t {variable}Count')
    return parameters


def get_db(ogn_file):
    with open(ogn_file) as fp:
        text = fp.read()
        db = json.loads(text)
    return db


def capitalize(word):
    return word[0].upper() + word[1:]


main()
