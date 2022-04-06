import glob
import os
import re

import toml


class Ext:
    def __init__(self, ext_name, version):
        assert ext_name is not None
        self.ext_name = ext_name
        self.version = version

    def __str__(self):
        return f'{self.ext_name} version {self.version}'


class Node:
    def __init__(self, file_path):
        self.file_path = file_path
        ext_dict = self._get_ext_dict(file_path)
        self.ext = Ext(self._get_ext_name(file_path), self._get_ext_version(ext_dict))
        self.dependencies = self._get_dependencies(ext_dict)

    def __str__(self):
        output = str(self.ext)
        for dep in self.dependencies:
            output += f'\n    {str(dep)}'
        return output

    @staticmethod
    def _get_ext_dict(file_path):
        try:
            d = toml.load(file_path)
        except toml.decoder.TomlDecodeError as e:
            print(file_path)
            raise e
        # print(json.dumps(d, sort_keys=True, indent=4))
        return d

    @staticmethod
    def _get_ext_name(file_path):
        path = file_path.split('/')
        m = re.match(r'.*/ext[^/]*/([^/]*).*/extension.toml', file_path)
        if not m:
            print(file_path)
            m = re.match(r'.*/([^/]*.kit)', file_path)
            if not m:
                print(file_path)
        assert m
        ext_name = m.group(1)
        print(file_path)
        print(ext_name)
        if ext_name == 'source':
            exit()

        return ext_name

    @staticmethod
    def _get_ext_version(ext_dict):

        if 'package' not in ext_dict.keys() or 'version' not in ext_dict['package']:
            version = '__unknown__'
        else:
            version = ext_dict['package']['version']

        return version

    @staticmethod
    def _get_dependencies(ext_dict):

        if 'dependencies' not in ext_dict.keys():
            return []

        output = []
        for ext_name in ext_dict['dependencies'].keys():
            if 'version' not in ext_dict['dependencies'][ext_name]:
                version = '__unknown__'
            else:
                version = ext_dict['dependencies'][ext_name]['version']
            output.append(Ext(ext_name, version))
        return output


def get_nodes(file_paths):
    return [Node(file_path) for file_path in file_paths]


def get_ext_files(path):
    files = glob.glob(f'{path}/**/extension.toml', recursive=True)
    return files


def get_source_kit_file(path):
    kit_map = {
        '/work/dev/particle-system': 'source/apps/omni.app.particle.system.kit'
    }
    return kit_map[path]


def get_matching_nodes(node: Node, nodes):
    print('**', type(node))
    print('**', node.ext.ext_name)
    for n in nodes:
        print(n.ext.ext_name, node.ext.ext_name)

    return [n for n in nodes if n.ext.ext_name == node.ext.ext_name]


def solve(kit_node, local_nodes, cached_nodes):
    print(kit_node)

    stack = []
    stack.append(kit_node)

    while len(stack) > 0:
        current_node = stack.pop()
        print(current_node)
        for dep in current_node.dependencies:
            nodes = get_matching_nodes(current_node, local_nodes)
            print(nodes)


def main():
    local_ext_files = get_ext_files(os.getcwd())
    local_nodes = get_nodes(local_ext_files)

    cached_ext_files = get_ext_files(f'{os.getenv("HOME")}/.cache/ov/exts')
    cached_nodes = get_nodes(cached_ext_files)

    source_kit_file = get_source_kit_file(os.getcwd())

    kit_node = Node(source_kit_file)
    solve(kit_node, local_nodes, cached_nodes)


if __name__ == '__main__':
    main()
