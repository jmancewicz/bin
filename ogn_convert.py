#!/usr/bin/env python3

import subprocess
import os
import re
import json

PIPE = subprocess.PIPE

python_dir = 'python'
scripts_dir = f'{python_dir}/scripts'
plugins_dir = f'plugins'
nodes_dir = f'nodes'
attribute_map = dict()
usd_types = dict()
usd_names = dict()


def execute(array):
    print(' '.join(array))
    subprocess.call(array)


def main(do_all):
    if do_all:
        reset()
        # already committed
        # move_scripts()
        # move_nodes()
        # remove_empty_dirs()
        # fix_scripts_import()

    scan_definitions_for_types()
    update_node_files()


def scan_definitions_for_types():
    def is_compute_node(line):
        return re.match(r'^def ComputeNode ', line)

    def is_open_block(line):
        return line.strip(' \n').endswith('{')

    def is_close_block(line):
        return line.strip(' \n').endswith('}')

    file_name = 'python/definitions'
    conflicting_types = set()
    with open(file_name) as fp:
        mapping = dict()
        node_type = None
        compute_node = False
        io_names = []
        for line in fp.readlines():
            if is_compute_node(line):
                compute_node = True
            if not compute_node:
                continue

            if is_open_block(line):
                mapping = dict()
                node_type = None
                io_names = []

            if is_close_block(line):
                if node_type is not None:
                    if node_type not in usd_types.keys():
                        usd_types[node_type] = mapping

                    for key in mapping.keys():
                        if key == 'node:type':
                            continue
                        if key in usd_types[node_type].keys():
                            if usd_types[node_type][key]['type'] != mapping[key]['type']:
                                new_key = f'{node_type} {key}'
                                type1, type2 = sorted([usd_types[node_type][key]['type'],
                                                       mapping[key]['type']])
                                conflicting_types.add(f'{new_key}: {type1} != {type2}')

                        usd_types[node_type][key] = mapping[key]

                usd_names[node_type] = io_names

                mapping = dict()
                node_type = None
                io_names = []
                compute_node = False

            m = re.match(r'^\s*(.+) ([\w:]+) = (.*)', line)
            if m:
                usd_type, name, default = m.groups()
                ogn_type, _ = translate_usd_to_ogn({'type': usd_type, 'default': None})

                default = parse_value(ogn_type, default)

                io_names.append(name)
                name = name.replace('inputs:', '')
                name = name.replace('outputs:', '')

                if name == 'node:type':
                    node_type = m.group(3).replace('"', '').replace('.', '_')
                mapping[name] = {
                    'description': [""],
                    'type': ogn_type,
                    'default': default
                }


def translate_usd_to_ogn(usd_type_data):
    usd_to_ogn = {
        'double': ['double', 0.0],
        'float': ['float', 0.0],
        'half': ['half', 0.0],
        'int': ['int', 0],
        'bool': ['bool', False],
        'token': ['token', 'empty'],
        'token[]': ['token[]', '[]'],
        'string': ['token', 'empty'],
        'point3f[]': ['float[3][]', []],
        'double3[]': ['double[3][]', []],
        'double2[]': ['double[2][]', []],
        'float3[]': ['float[3][]', []],
        'float2[]': ['float[2][]', []],
        'half3[]': ['half[3][]', []],
        'half2[]': ['half[2][]', []],
        'int3[]': ['int[3][]', []],
        'int2[]': ['int[2][]', []],
        'double[]': ['double[]', []],
        'float[]': ['float[]', []],
        'int[]': ['int[]', []],
        'float3': ['float[3]', [0, 0, 0]],
        'int2': ['int[2]', [0, 0]],
        'int3': ['int[3]', [0, 0, 0]],
        'double3': ['double[3]', [0, 0, 0]],
        'normal3d': ['normald[3]', [0, 1, 0]],
        'normal3f': ['normalf[3]', [0, 1, 0]],
        'normal3h': ['normalh[3]', [0, 1, 0]],
        'normal3d[]': ['normald[3][]', []],
        'normal3f[]': ['normalf[3][]', []],
        'normal3h[]': ['normalh[3][]', []],
        'quatd[]': ['quatd[4][]', []],
        'quatf[]': ['quatf[4][]', []],
        'quath[]': ['quath[4][]', []],

    }
    ogn_to_usd = dict([[value[0], key] for key, value in usd_to_ogn.items()])

    usd_type = usd_type_data['type']
    usd_type = usd_type.replace('custom ', '')
    default = usd_type_data['default']

    # Is it already ogn?
    if usd_type in ogn_to_usd.keys():
        return [usd_type, default]

    if usd_type not in usd_to_ogn.keys():
        print(f'unknown usd type {usd_type}')
        exit()

    ogn_type = usd_to_ogn[usd_type][0]
    if default is None:
        default = usd_to_ogn[usd_type][1]

    return [ogn_type, default]


def parse_value(value_type, default):
    try:
        if default.startswith('[') and default.endswith(']'):
            default = eval(default)
        elif default.startswith('(') and default.endswith(')'):
            default = list(eval(default))

        if value_type == 'float_or_int':
            value_type = 'float' if '.' in default else 'int'

        if value_type == 'int':
            default = int(default)
        if value_type == 'float':
            default = default.replace('f', '')
            default = float(default)
        if value_type == 'bool':
            if default.lower() == 'true':
                default = True
            else:
                default = False
        return default

    except Exception as e:
        print(f'Warning 1: {e}')
        return None


def get_usda_files(directory):
    process = subprocess.Popen(['find', directory, '-type', 'f', '-name', '*.usda'],
                               stdout=PIPE, stderr=PIPE)
    stdoutput, stderroutput = process.communicate()
    files = stdoutput.decode().split('\n')
    return files


def reset():
    execute(['git', 'reset', '--hard', 'HEAD'])


def add(file_name):
    execute(['git', 'add', file_name])


def move_scripts():
    try:
        for item in os.listdir(scripts_dir):
            execute(['git', 'mv', f'{scripts_dir}/{item}', f'{python_dir}/{item}'])
    except Exception as e:
        print(f'Error 1: {e}')
        raise e


def move_nodes():
    try:
        for item in os.listdir(plugins_dir):
            if file_contains(f'{plugins_dir}/{item}', '::getNodeType'):
                plugin_cpp = f'{plugins_dir}/{item}'
                node_cpp = f'{nodes_dir}/Ogn{item}'
                node_cpp = node_cpp.replace('Node.cpp', '.cpp')
                node_ogn = node_cpp.replace('.cpp', '.ogn')
                execute(['git', 'mv', plugin_cpp, node_cpp])
                # execute(['touch', node_ogn])
                # execute(['git', 'add', node_ogn])

    except Exception as e:
        print(f'Error 2: {e}')
        raise e


def fix_scripts_import():
    execute(['sed', '-i', r's/from \.scripts/from /', f'{python_dir}/__init__.py'])


def file_contains(file_name, text):
    process = subprocess.Popen(['grep', '-l', text, file_name], stdout=PIPE, stderr=PIPE)
    stdoutput, stderroutput = process.communicate()
    return len(stdoutput) > 0


def remove_empty_dirs():
    execute(['find', '.', '-empty', '-type', 'd', '-delete'])


def update_node_files():
    try:
        for item in sorted(os.listdir(nodes_dir)):
            if item.endswith('.cpp'):
                update_node_file(f'{nodes_dir}/{item}')
    except Exception as e:
        print(f'Error 3: {e}')
        raise e


class OgnNode:
    def __init__(self, node_cpp):
        self.var_name_map = dict()
        self.ogn_dict = dict()
        self.node_cpp = node_cpp
        self.node_ogn = self.node_cpp.replace('.cpp', '.ogn')
        # self.node_ogn = self.node_ogn.replace('/', '/__')

        self.lines = []
        self.interface = None

        self.basename = re.sub('.*/', '', self.node_cpp).replace('.cpp', '')

    def update_cpp(self):
        with open(self.node_cpp) as fp:
            for line in fp.readlines():
                self.lines.append(line)

        self.add_node_type_to_ogn_dict()
        self.get_var_and_name()
        self.replace_get_attribute_with_db_call()
        self.add_database_include()
        self.adjust_relative_includes()
        self.replace_context_with_database()
        self.rename_struct()
        self.remove_get_node_type()
        self.remove_abi_setup()
        self.remove_blank_lines_between_inputs()
        self.remove_using_omni_graph_core()
        self.add_register_ogn_node()
        self.remove_more_than_two_blank_lines()
        self.find_min_and_max()
        self.update_plug_strings()

        # self.write_temp_cpp()
        self.write_cpp()

    def update_ogn(self):
        self.merge_definitions_to_ogn()
        self.merge_ogn()
        self.convert_usd_types_to_ogn()
        self.expand_nested_ogn()
        self.write_ogn()
        add(self.node_ogn)

    def write_temp_cpp(self):
        tmp_file = self.node_cpp.replace('/Ogn', '/__Ogn')
        if tmp_file != self.node_cpp:
            with open(tmp_file, 'w') as fp:
                fp.writelines(self.lines)

    def write_cpp(self):
        with open(self.node_cpp, 'w') as fp:
            fp.writelines(self.lines)

    def adjust_relative_includes(self):
        lines = []
        for line in self.lines:
            line = re.sub(r'^#include "', '#include "../plugins/', line)
            lines.append(line)
        self.lines = lines

    def merge_definitions_to_ogn(self):
        node_type = list(self.ogn_dict.keys())[0]
        for key in usd_types[node_type]:
            ogn_key = key.replace('input:', '')
            if ogn_key not in self.ogn_dict[node_type]['inputs'].keys():
                if key == 'node:type':
                    continue
                print('Missing', key, list(self.ogn_dict.keys()))
                self.ogn_dict[node_type]['inputs'][ogn_key] = usd_types[node_type][key]

    def merge_ogn(self):
        node_ogn = self.node_cpp.replace('.cpp', '.ogn')
        node_type = list(self.ogn_dict.keys())[0]
        try:
            with open(node_ogn) as fp:
                previous_ogn_dict = json.load(fp)
            # This is for debugging so I can diff the files
            with open(node_ogn, 'w') as fp:
                output = json.dumps(previous_ogn_dict, indent=4, sort_keys=True)
                output = re.sub(r'\[\n\s*"([^"]*)"\n\s*\]', r'["\1"]', output)
                fp.write(output)

            # Add missing attrs from existing ogn file
            for io in ['inputs', 'outputs']:
                for key in previous_ogn_dict[node_type][io].keys():
                    if key not in self.ogn_dict[node_type][io].keys():
                        print('Missing', key, list(self.ogn_dict.keys()))
                        self.ogn_dict[node_type][io][key] = previous_ogn_dict[node_type][io][key]

            # Copy description from existing ogn file
            self.ogn_dict[node_type]['description'] = \
                previous_ogn_dict[node_type]['description']
            for io in ['inputs', 'outputs']:
                for key in previous_ogn_dict[node_type][io].keys():
                    if key in self.ogn_dict[node_type][io].keys():
                        self.ogn_dict[node_type][io][key]['description'] = \
                            previous_ogn_dict[node_type][io][key]['description']

        except Exception as e:
            # print(f'Error 4: {e}')
            # raise e
            pass

    def convert_usd_types_to_ogn(self):
        usd_to_ogn = {
            'color3d': 'colord[3]',
            'color3f': 'colorf[3]',
            'color3h': 'colorh[3]',
            'color4d': 'colord[4]',
            'color4f': 'colorf[4]',
            'color4h': 'colorh[4]',
            'normal3d': 'normald[3]',
            'normal3f': 'normalf[3]',
            'normal3h': 'normalh[3]',
            'pointd': 'pointd[3]',
            'pointf': 'pointf[3]',
            'pointh': 'pointh[3]',
            'point3d': 'double[3]',
            'point3f': 'float[3]',
            'point3h': 'half[3]',
            'quat4d': 'quatd[4]',
            'quat4f': 'quatf[4]',
            'quat4h': 'quath[4]',
            'texCoord2d': 'texcoordd[2]',
            'texCoord2f': 'texcoordf[2]',
            'texCoord2h': 'texcoordh[2]',
            'texCoord3d': 'texcoordd[3]',
            'texCoord3f': 'texcoordf[3]',
            'texCoord3h': 'texcoordh[3]',
            'timecode': 'timecode',
            'vector3d': 'vectord[3]',
            'vector3f': 'vectorf[3]',
            'vector3h': 'vectorh[3]',
            'matrixd': 'matrixd',
        }

        node_type = list(self.ogn_dict.keys())[0]
        for io in ['inputs', 'outputs']:
            for name in self.ogn_dict[node_type][io].keys():
                attr_type = self.ogn_dict[node_type][io][name]['type']
                for usd, ogn in usd_to_ogn.items():
                    if attr_type.startswith(usd):
                        self.ogn_dict[node_type][io][name]['type'] = attr_type.replace(usd, ogn)

    def expand_nested_ogn(self):
        node_type = list(self.ogn_dict.keys())[0]
        for io in ['inputs', 'outputs']:
            to_delete = []
            to_add = dict()
            for name in self.ogn_dict[node_type][io].keys():
                if ':' in name:
                    names = name.split(':')
                    if len(names) > 2:
                        raise('deep namespaces not supported')
                    if names[0] not in to_add:
                        to_add[names[0]] = dict()
                    to_add[names[0]][names[1]] = self.ogn_dict[node_type][io][name]
                    to_delete.append(name)

            for name, data in to_add.items():
                if name not in self.ogn_dict[node_type][io]:
                    self.ogn_dict[node_type][io][name] = data
                    print(self.ogn_dict[node_type][io][name])
                else:
                    for subname, subdata in data.items():
                        self.ogn_dict[node_type][io][name][subname] = subdata

            for name in to_delete:
                del self.ogn_dict[node_type][io][name]

    def write_ogn(self):
        with open(self.node_ogn, 'w') as fp:
            output = json.dumps(self.ogn_dict, indent=4, sort_keys=True)
            output = re.sub(r'\[\n\s*"([^"]*)"\n\s*\]', r'["\1"]', output)
            fp.write(output)

    def replace_context_with_database(self):
        context = None
        node = None
        add_abi = False
        lines = []
        for line in self.lines:
            m = re.match(r'.*const GraphContextObj& (\w+), const NodeObj& (\w+)', line)
            if m:
                context = m.group(1)
                node = m.group(2)
                line = re.sub(r'const GraphContextObj& \w+, const NodeObj& \w+',
                              f'{self.basename}Database& db', line)
                add_abi = True

            # Use the IToken interface to get the text of the token
            m = re.match(r'^(\s*\w*:*string .* = )(db.inputs.*);\n', line)
            if m:
                line = f'{m.group(1)}{context}.iToken->getText({m.group(2)});\n'

            lines.append(line)
            if '{' in line and add_abi:
                lines.append(f'        auto& {node} = db.abi_node();\n')
                lines.append(f'        auto& {context} = db.abi_context();\n\n')
                add_abi = False

        self.lines = lines

    def add_node_type_to_ogn_dict(self):
        lines = []
        for line in self.lines:
            m = re.match(r'\s*return\s+"([\w.]+)";', line)
            if m:
                node_type = m.group(1)
                node_type = node_type.replace('.', '_')
                self.ogn_dict[node_type] = {
                    'version': 1,
                    'description': [""],
                    'inputs': dict(),
                    'outputs': dict(),
                }
            lines.append(line)
        self.lines = lines

    def add_database_include(self):
        lines = []
        header_added = False
        for line in self.lines:
            if not header_added and line.startswith('#include'):
                header = f'{self.basename}Database.h'
                include = f'#include <{header}>\n'
                lines.append(include)
                header_added = True
            lines.append(line)
        self.lines = lines

    def get_var_and_name(self):
        lines = []
        for i, line in enumerate(self.lines):
            m = re.match(r'\s*Plug\s+([\w:]+).*"(.*)"', line)
            if m:
                var, name = m.groups()
                self.var_name_map[var] = name
                if i < len(self.lines) - 1:
                    m1 = self.get_context_attribute_match(self.lines[i + 1])
                    if m1:
                        continue
            lines.append(line)
        self.lines = lines

    def replace_get_attribute_with_db_call(self):
        lines = []
        for line in self.lines:
            m = self.get_context_attribute_match(line)
            if m:
                pre, var, flag = m.groups()

                cpp_type_from_code, ogn_type_from_code = self.get_value_type(line)
                if cpp_type_from_code != 'pointer':
                    io = 'inputs' if flag == 'kReadOnly' else 'outputs'

                    name = self.var_name_map[var]

                    pre = re.sub(r'^(\s*)const .+ (\w+) = ', r'\1const auto& \2 = ', pre)
                    pre = re.sub(r'^(\s*)\w+ (\w+) = ', r'\1auto \2 = ', pre)

                    line = f'{pre}db.{io}.{name}();\n'
                    node_type = list(self.ogn_dict.keys())[0]

                    usd_type_data = usd_types[node_type][name]
                    ogn_type, default = translate_usd_to_ogn(usd_type_data)

                    if ogn_type == 'float3':
                        raise ('Error')

                    if ogn_type_from_code != ogn_type:
                        print(f'different types for {self.basename} {name} {ogn_type_from_code} and'
                              f' {ogn_type}')
                        exit()

                    self.ogn_dict[node_type][io][name] = {
                        'description': [""],
                        'type': ogn_type,
                        'default': default
                    }

                    # Token requires a default
                    if ogn_type == 'token':
                        self.ogn_dict[node_type][io][name]["default"] = 'unknown'
            lines.append(line)
        self.lines = lines

    @staticmethod
    def get_value_type(line):

        cpp_ogn_type_map = \
            {
                'bool': 'bool',
                'double': 'double',
                'float': 'float',
                'half': 'half',
                'int': 'int',
                'int32_t': 'int',
                'int64_t': 'int64',
                'GfVec3fArray': 'float[3][]',
                'FloatArray': 'float[]',
                'pxr::GfVec3f': 'float[3]',
                'std::string': 'token',
            }
        m = re.match(r'^\s*(\S.*)\s+\w+\s*=', line)
        if m:
            cpp_type = m.group(1)
            cpp_type = cpp_type.replace('const ', '')
            cpp_type = cpp_type.replace(' ', '')

            if cpp_type.endswith('*'):
                return 'pointer', 'pointer'

            if cpp_type not in cpp_ogn_type_map.keys():
                print(f'cpp_type {cpp_type} not found.')
            ogn_type = cpp_ogn_type_map[cpp_type]
            return cpp_type, ogn_type
        return 'unknown', 'unknown'

    def rename_struct(self):
        lines = []
        for line in self.lines:
            m = re.match(r'struct (\w+)', line)
            if m:
                line = re.sub(r'struct (\w+)', f'class {self.basename}', line)
            lines.append(line)
        self.lines = lines

    def remove_get_node_type(self):
        lines = []
        skip = False
        for line in self.lines:
            m = re.match(r'\s*static', line)
            if m:
                skip = False

            m = re.match(r'\s*static const char\* getNodeType\(\)', line)
            if m:
                skip = True

            if not skip:
                lines.append(line)
        self.lines = lines

    def remove_abi_setup(self):
        lines = []
        state = 0
        for line in self.lines:
            if line.startswith('INodeType '):
                self.interface = re.match(r'INodeType (\S*)', line).group(1)
                state = 1

            if state == 0:
                lines.append(line)

            if line.startswith('}'):
                state = 2

            if state == 2:
                if len(line.strip(' \n')) == 0:
                    state = 0

        self.lines = lines

    def remove_using_omni_graph_core(self):
        lines = []
        for line in self.lines:
            if line.startswith('using omni::graph::core::'):
                continue
            lines.append(line)

        self.lines = lines

    def add_register_ogn_node(self):
        self.lines.append('\nREGISTER_OGN_NODE()\n')

    def remove_more_than_two_blank_lines(self):
        lines = []
        count = 0
        for line in self.lines:
            if len(line.strip(' \n')) == 0:
                count += 1
            else:
                count = 0

            if count < 3:
                lines.append(line)

        self.lines = lines

    def update_plug_strings(self):
        node_type = list(self.ogn_dict.keys())[0]
        lines = []
        for line in self.lines:
            m = re.match(r'\s*Plug\s+([\w:]+).*"(.*)"', line)
            if m:
                var, name = m.groups()
                new_name = self.get_name_name(name)
                print(name, usd_names[node_type])

            lines.append(line)

        self.lines = lines


    def get_name_name(self, name):
        node_type = list(self.ogn_dict.keys())[0]
        new_name = name

        # Special substitution
        new_name = new_name.replace('primvars:st:indices', 'primvars:st_indices')
        names = new_name.split(':')

        if len(names) > 1:
            if names[0] in ['input', 'inputs']:
                names[0] = 'inputs'
                new_name = ':'.join(names)
            if names[0] in ['output', 'outputs']:
                names[0] = 'outputs'
                new_name = ':'.join(names)

        for io in ['inputs', 'outputs']:
            if f'{io}:{name}' in usd_names[node_type]:
                new_name = f'{io}:{name}'

        print('GET_NEW', name, new_name)
        if new_name not in usd_names[node_type]:
            print(f'Not sub found for {node_type} {name}')
            print(usd_names[node_type])
            raise Exception(f'Not substitution found for {node_type} {name}')

        return new_name

    def remove_blank_lines_between_inputs(self):
        start_line = None
        for i, line in enumerate(self.lines):
            if 'db.inputs' in line:
                if start_line is not None:
                    for j in range(start_line, i):
                        self.lines[j] = ''
                start_line = i + 1
            else:
                if re.match(r'.*\w', line):
                    start_line = None

    def find_min_and_max(self):
        node_type = list(self.ogn_dict.keys())[0]
        var_name_map = dict()
        for i, line in enumerate(self.lines):
            if i < len(self.lines) - 1:
                next_line = self.lines[i + 1]
            else:
                next_line = ''

            m = re.match(r'^.*\s(\w+) = db.inputs.(\w+)', line)
            if m:
                var, name = m.groups()
                var_name_map[var] = name

            m = re.match(r'^\s*(\w+) = (\S+);', next_line)
            if m:
                eq_var, eq_value = m.groups()
                eq_value = self.remove_casts(eq_value)

                m = re.match(r'^.* if \((\w+) ([<>]) (\S+)\)', line)
                if m:
                    var, min_max, value = m.groups()
                    if eq_var == var:
                        value = parse_value('float_or_int', value)
                        eq_value = parse_value('float_or_int', eq_value)
                        if value is None or eq_value is None:
                            continue
                        if eq_value != value:
                            print(f'Different min max values for {var} {eq_value} {value}')
                            raise Exception('Blerg')
                        min_max = 'minimum' if min_max == '<' else 'maximum'
                        name = var_name_map[var]
                        if name in self.ogn_dict[node_type]['inputs'].keys():
                            self.ogn_dict[node_type]['inputs'][name][min_max] = value

    @staticmethod
    def remove_casts(value):
        value = value.replace('(bool)', '')
        value = value.replace('(double)', '')
        value = value.replace('(float)', '')
        value = value.replace('(half)', '')
        value = value.replace('(pxr::GfHalf)', '')
        value = value.replace('(int32_t)', '')
        value = value.replace('(int64_t)', '')
        value = value.replace('(int)', '')
        return value

    @staticmethod
    def get_context_attribute_match(line):
        m = re.match(r'(.*\w\s+\w+\s+=\s*).*iContext->getAttribute\(\w+\s*,\s*(\w+),\s*(\w+)\)',
                     line)
        return m

    def remove_node_from_plugin_interface(self):
        if self.interface is not None:
            execute(['sed', '-i', '-e', f'/{self.interface}/d', 'plugins/PluginInterface.cpp'])


def update_node_file(node_cpp):
    ogn_node = OgnNode(node_cpp)
    ogn_node.update_cpp()
    ogn_node.update_ogn()

    ogn_node.remove_node_from_plugin_interface()

    print(f'Updated {node_cpp}')


#    exit(0)


main(True)
# main(False)
