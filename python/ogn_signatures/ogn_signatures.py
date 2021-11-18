#!/usr/bin/env python3

import argparse
import json

from write_attrs import get_attrs_from

parser = argparse.ArgumentParser(description='get signatures from ogn file')
parser.add_argument('ogn_files', type=str, nargs='*', help='ogn files')
parser.add_argument('-g', '--gpu', action='store_true', help='add _gpu to types')
parser.add_argument('-c', '--call', action='store_true', help='write the call')
parser.add_argument('-cr', '--call-raw', action='store_true', help='write the call without ()')
parser.add_argument('-cg', '--call-gpu', action='store_true', help='write the call with gpu')
parser.add_argument('-cc', '--call-cpu', action='store_true', help='write the call with cpu')
parser.add_argument('-cv', '--call-vars', action='store_true', help='write the call with vars')
parser.add_argument('-cl', '--cls', action='store_true', help='write the class')
parser.add_argument('-a', '--attrs', action='store_true', help='write the attrs')
args = parser.parse_args()


def main():
    for ogn_file in args.ogn_files:
        if args.cls:
            signature = get_classes_from(ogn_file)
        if args.attrs:
            signature = get_attrs_from(ogn_file)
        else:
            signature = get_signatures_from(ogn_file, args.gpu, args.call, args.call_cpu,
                                            args.call_gpu, args.call_vars, args.call_raw)
        print(ogn_file)
        print(signature)


def get_signatures_from(ogn_file, add_gpu, call, call_cpu, call_gpu, call_vars, call_raw):
    db = get_db(ogn_file)

    parameters = []
    signature = ''
    for key in db.keys():
        for namespace, raw_var, variable, ogn_type in get_namespace_var(db[key]):
            is_array = ogn_type.endswith('[]')
            var_type = get_data_type(namespace, ogn_type)

            parameters.append(get_parameter_statements(namespace, raw_var, variable,
                                                       var_type, is_array, add_gpu, call,
                                                       call_cpu, call_gpu,
                                                       call_vars, call_raw))

        # parameters = sorted(parameters, key=lambda x: x[0])
        parameters = [item for sublist in parameters for item in sublist]
        if call_vars:
            parameters = [p.split(':')[1] for p in parameters]

        prefix = f'extern "C" void {key}('
        postfix = ');\n'
        indent = ' ' * len(prefix)
        signature += prefix + f',\n{indent}'.join(parameters) + postfix
    return signature


def get_classes_from(ogn_file):
    db = get_db(ogn_file)

    signature = ''
    for key in db.keys():
        class_data = get_class_from(db[key], key)
        signature += class_data
    return signature


def get_class_from(dictionary, key):
    class_name = get_class_name(key)
    signature = f'class {class_name}\n'
    signature += '{\n'
    signature += 'private:\n'
    signature += get_class_member_data(dictionary)
    signature += 'public:\n'
    signature += get_class_cpu_methods(dictionary)
    signature += get_class_gpu_methods(dictionary)
    signature += get_class_constructor(dictionary, class_name)
    signature += '};\n'
    return signature


def get_class_name(key):
    return f'{capitalize(key)}Data'


def get_class_member_data(dictionary):
    parameters = []
    for namespace, raw_var, variable, ogn_type in get_namespace_var(dictionary):
        var_type = get_data_type(namespace, ogn_type)
        variable = f'm_{variable}'
        parameters.append(get_parameter_statements(namespace, raw_var, variable, var_type))

    parameters = [item for sublist in parameters for item in sublist]

    indent = ' ' * 4
    signature = indent + f';\n{indent}'.join(parameters) + ';\n\n'
    return signature


def get_class_cpu_methods(dictionary):
    parameters = []
    for namespace, raw_var, variable, ogn_type in get_namespace_var(dictionary):
        var_type = get_cpu_type(namespace, ogn_type)
        parameters.append([f'{var_type} {variable}() {{return m_{variable}.cpu();}}'])

    parameters = [item for sublist in parameters for item in sublist]

    indent = ' ' * 4
    signature = indent + f'\n{indent}'.join(parameters) + '\n\n'
    return signature


def get_class_gpu_methods(dictionary):
    parameters = []
    for namespace, raw_var, variable, ogn_type in get_namespace_var(dictionary):
        var_type = get_gpu_type(namespace, ogn_type)

        if needs_reinterpret(var_type):
            output = f'reinterpret_cast<{var_type}>(m_{variable}.gpu())'
        else:
            output = f'm_{variable}.gpu()'

        is_array = ogn_type.endswith('[]')
        if is_array:
            parameters.append([f'{var_type} dev_{variable}() {{return {output};}}'])

    parameters = [item for sublist in parameters for item in sublist]

    indent = ' ' * 4
    signature = indent + f'\n{indent}'.join(parameters) + '\n\n'
    return signature


def needs_reinterpret(var_type):
    return 'float3' in var_type or 'int3' in var_type or 'matrix3' in var_type or 'matrix4' in \
           var_type


def get_class_constructor(dictionary, class_name):
    parameters = []
    initializations = []
    for namespace, raw_var, variable, ogn_type in get_namespace_var(dictionary):
        var_type = get_data_type(namespace, ogn_type)
        parameters.append(get_parameter_statements(namespace, raw_var, variable, var_type))
        initializations.append(f'm_{variable}({variable})')
    parameters = [item for sublist in parameters for item in sublist]

    prefix = f'    inline {class_name}('
    postfix = ')\n'
    indent = ' ' * len(prefix)
    signature = prefix + f',\n{indent}'.join(parameters) + postfix

    indent = ' ' * 8
    prefix = f'{indent}:'
    postfix = '{}\n'
    signature += prefix + f',\n{indent}'.join(initializations) + postfix
    return signature


def get_namespace_var(dictionary):
    keys = dictionary.keys()
    namespaces = ['inputs', 'state', 'outputs']
    used = set()
    for namespace in namespaces:
        if namespace in keys:
            for raw_var in sorted(dictionary[namespace].keys()):
                if raw_var.startswith('$'):
                    continue
                d = dictionary[namespace][raw_var]
                print(namespace, raw_var)
                assert 'type' in d.keys()
                variable = f'{namespace}{capitalize(raw_var)}' if raw_var in used else raw_var
                ogn_type = d['type']
                used.add(raw_var)
                yield namespace, raw_var, variable, ogn_type


def get_data_type(namespace, var_type):
    type_map = {
        'bundle': 'bundle',
        'int': 'int',
        'double': 'double',
        'float': 'float',
        'bool': 'bool',
        'float[3]': 'GfVec3f',
        'pointf[3]': 'GfVec3f',
        'int[3]': 'GfVec3i',
        'matrixd[4]': 'GfMatrix4d',
        'matrixd[3]': 'GfMatrix3d',
    }
    is_array = var_type.endswith('[]')
    if is_array:
        var_type = var_type[:-2]
    assert var_type in type_map.keys()

    type_name = type_map[var_type]

    is_const = namespace == 'inputs'

    if is_array:
        array = 'DualArrayInput' if is_const else 'DualArrayOutput'
        type_name = f'{array}<{type_name}>&'
    else:
        scalar = 'DualInput' if is_const else 'DualOutput'
        if scalar == '':
            type_name = f'{type_name}&'
        else:
            type_name = f'{scalar}<{type_name}>&'

    return type_name


def get_cpu_type(namespace, var_type):
    type_map = {
        'bundle': 'bundle',
        'int': 'int',
        'double': 'double',
        'float': 'float',
        'bool': 'bool',
        'float[3]': 'GfVec3f',
        'pointf[3]': 'GfVec3f',
        'int[3]': 'GfVec3i',
        'matrixd[4]': 'GfMatrix4d',
        'matrixd[3]': 'GfMatrix3d',
    }
    is_array = var_type.endswith('[]')
    if is_array:
        var_type = var_type[:-2]
    assert var_type in type_map.keys()

    type_name = type_map[var_type]

    is_const = namespace == 'inputs'

    if is_array:
        array = 'const_array' if is_const else 'array'
        type_name = f'{array}<{type_name}>&'
    else:
        type_name = f'{type_name}&'

    if is_const:
        type_name = f'const {type_name}'

    return type_name


def get_gpu_type(namespace, var_type):
    type_map = {
        'bundle': 'bundle',
        'int': 'int',
        'double': 'double',
        'float': 'float',
        'bool': 'bool',
        'float[3]': 'float3',
        'pointf[3]': 'float3',
        'int[3]': 'int3',
        'matrixd[4]': 'matrix4',
        'matrixd[3]': 'matrix3',
    }

    is_array = var_type.endswith('[]')
    if is_array:
        var_type = var_type[:-2]
    assert var_type in type_map.keys()

    type_name = type_map[var_type]

    is_const = namespace == 'inputs'

    if is_array:
        type_name = f'{type_name}**'
    else:
        type_name = f'{type_name}&'

    if is_const:
        type_name = f'const {type_name}'

    return type_name


def get_parameter_statements(namespace, raw_var, variable, var_type, is_array=False, add_gpu=False,
                             call=False, call_cpu=False, call_gpu=False, call_vars=False,
                             call_raw=False):
    is_array = False

    parameters = []
    if call_vars:
        parameters.append(f'{namespace}:{variable}')
        if is_array:
            parameters.append(f'{namespace}:{variable}Count')
    elif call or call_cpu or call_gpu or call_raw:
        if call_cpu:
            suffix = '.cpu()' + ('.data()' if is_array else '')
        elif call_gpu:
            suffix = '.gpu()'
        elif call_raw:
            suffix = ''
        else:
            suffix = '()'
        parameters.append(f'db.{namespace}.{raw_var}{suffix}')
        if is_array:
            parameters.append(f'db.{namespace}.{raw_var}.size()')
    else:
        suffix = '_t_gpu' if add_gpu else '_t'
        # parameters.append(f'{namespace}::{raw_var}{suffix} {variable}')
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
