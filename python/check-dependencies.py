import glob
import os
import toml
import json
import re
import subprocess


def get_ext_files(path):
    files = glob.glob(f'{path}/**/extension.toml', recursive=True)
    return files


def get_ext_dict(file_path):
    try:
        d = toml.load(file_path)
    except toml.decoder.TomlDecodeError as e:
        print(file_path)
        raise e
    return d


def get_dependencies(ext_dict):
    assert 'dependencies' in ext_dict.keys()
    return ext_dict['dependencies'].keys()


def get_imports(ext_file):
    local_module = re.match(r'.*/source/extensions/([^/]+)', ext_file).group(1)
    ext_root = re.match(fr'(.*/source/extensions/{local_module})', ext_file).group(1)
    output = subprocess.check_output(['git', 'grep', '-P',
                                      r'^\s*(import omni|from omni.* import)',
                                      '*.py', ext_root]).decode("utf-8").split('\n')
    imports = []
    test_imports = []

    for line in output[:-1]:
        m = re.match(r'(.*):\s*\w+\s+(\S+).*', line)
        assert m
        file_path, module = m.groups()
        if module.startswith(local_module):
            continue

        if '/tests/' in file_path:
            test_imports.append(module)
        else:
            imports.append(module)

    imports = list(sorted(set(imports)))
    test_imports = list(sorted(set(test_imports)))

    return imports, test_imports


def imported(dependencies, module):
    for dependency in dependencies:
        if module == dependency or module.startswith(f'{dependency}.'):
            print(module, dependency)
            return True

    print(f'module {module} not in {dependencies}')
    return False


def check_dependencies(ext_file):
    print(ext_file)
    ext_dict = get_ext_dict(ext_file)
    print(json.dumps(ext_dict, sort_keys=True, indent=4))
    dependencies = get_dependencies(ext_dict)
    print(dependencies)
    imports, test_imports = get_imports(ext_file)
    print('I', imports)
    print('I', test_imports)

    missing = []
    for module in imports:
        if not imported(dependencies, module):
            missing.append(module)

    for module in missing:
        print(f'{module} = {{}}')


def main():
    ext_files = get_ext_files(os.getcwd())
    print(ext_files)
    for ext_file in ext_files:
        check_dependencies(ext_file)


if __name__ == '__main__':
    main()
