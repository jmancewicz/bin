import json
import re


def get_attrs_from(ogn_file):
    db = get_db(ogn_file)

    signature = ''
    for key in db.keys():
        class_data = get_attr_from(db[key], key)
        signature += class_data
    return signature


def get_attr_from(dictionary, key):
    signature = f''
    signature += get_attrs_cpu_methods(dictionary)
    signature += get_attrs_gpu_methods(dictionary)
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


def get_attrs_methods(dictionary, get_gpu_type_func, only_arrays, getter):
    parameters = []
    for namespace, raw_var, variable, ogn_type in get_namespace_var(dictionary):
        var_type = get_gpu_type_func(namespace, ogn_type)
        var_attr_type = get_attr_type(namespace, ogn_type)

        output = f'm_{variable}.get{getter}<{var_attr_type}>()->data()'
        if needs_reinterpret(var_type):
            output = f'reinterpret_cast<{var_type}>({output})'

        is_array = ogn_type.endswith('[]')
        if not only_arrays or is_array:
            parameters.append([f'{var_type} {variable}{getter}() {{return {output};}}'])

    parameters = [item for sublist in parameters for item in sublist]

    indent = ' ' * 4
    signature = indent + f'\n{indent}'.join(parameters) + '\n\n'
    return signature


def get_attrs_cpu_methods(dictionary):
    return get_attrs_methods(dictionary, get_cpu_type, only_arrays=False, getter='Cpu')


def get_attrs_gpu_methods(dictionary):
    return get_attrs_methods(dictionary, get_gpu_type, only_arrays=True, getter='Gpu')


def get_attr_type(namespace, var_type):
    type_map = {
        'bundle': 'bundle',
        'int': 'int',
        'double': 'double',
        'float': 'float',
        'bool': 'bool',
        'float[3]': 'float[3]',
        'pointf[3]': 'float[3]',
        'int[3]': 'int[3]',
        'matrixd[4]': 'double[16]',
        'matrixd[3]': 'double[9]',
    }
    is_array = var_type.endswith('[]')
    if is_array:
        var_type = var_type[:-2]
    assert var_type in type_map.keys()

    type_name = type_map[var_type]

    is_const = namespace == 'inputs'

    if is_array:
        type_name = re.sub(r'(\w+)(.*)', r'\1[]\2', type_name)
    # else:
    #     scalar = 'DualInput' if is_const else 'DualOutput'
    #     if scalar == '':
    #         type_name = f'{type_name}&'
    #     else:
    #         type_name = f'{scalar}<{type_name}>&'

    return type_name


def get_cpu_type(namespace, var_type):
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
        type_name = f'{type_name}*'
    else:
        type_name = f'{type_name}&'

    # if is_array:
    #     array = 'const_array' if is_const else 'array'
    #     type_name = f'{array}<{type_name}>&'
    # else:
    #     type_name = f'{type_name}&'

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
    # else:
    #     type_name = f'{type_name}&'

    if is_const:
        type_name = f'const {type_name}'

    return type_name


def needs_reinterpret(var_type):
    return 'float3' in var_type or 'int3' in var_type or 'matrix3' in var_type or 'matrix4' in \
           var_type


def get_db(ogn_file):
    with open(ogn_file) as fp:
        text = fp.read()
        db = json.loads(text)
    return db


def capitalize(word):
    return word[0].upper() + word[1:]
