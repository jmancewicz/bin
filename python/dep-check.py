#!/usr/bin/env python3

import glob
import toml
import re


class Extension:
    def __init__(self, name, dependencies, test_dependencies, root):
        self.name = name
        self.dependencies = dependencies
        self.test_dependencies = test_dependencies
        self.root = root


def get_extensions():
    files = glob.glob('source/**/extension.toml', recursive=True)
    extensions = []
    for file in files:
        assert file.endswith('config/extension.toml')
        root = file.replace('config/extension.toml', '')
        with open(file) as fp:
            data = toml.load(fp)
            name = get_extension_name(data)
            dependencies = get_dependencies(data)
            test_dependencies = get_test_dependencies(data)
            imports = get_imports(root)
            extensions.append(Extension(name, dependencies, test_dependencies, root))
    return extensions


def get_extension_name(data):
    assert data.get("python") is not None
    assert data.get("python").get("module") is not None
    for i in data.get("python").get("module"):
        assert i.get("name") is not None
        name = i.get("name")
        if ".test" not in name:
            return name


def get_dependencies(data):
    assert data.get("dependencies") is not None
    return list(data.get("dependencies").keys())


def get_test_dependencies(data):
    test = data.get("test")
    assert test is not None
    test_dependencies = []
    if isinstance(test, list):
        for item in test:
            test_dependencies.extend(item.get("dependencies", []))
    if isinstance(test, dict):
        test_dependencies.extend(test.get("dependencies", []))
    return test_dependencies


def get_imports(root):
    files = glob.glob(f'{root}/**/*.py', recursive=True)
    print('    ' + '\n    '.join(files))
    imports = []
    for file in files:
        with open(file) as fp:
            for line in fp.readlines():
                m = re.match(r'import (\S+).*', line)
                if m:
                    print(m.group(1))

def main():
    extensions = get_extensions()


if __name__ == '__main__':
    main()
