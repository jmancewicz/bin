#!/usr/bin/env python3
import os
import sys
import re
import inspect

scavenger_file_name = '/tmp/scavenger.used'


def decorator_fun(func):
    scavenger_file_name = '/tmp/scavenger.used'

    def inner(*args, **kwargs):
        with open(scavenger_file_name, 'a+') as fp:
            # fp.write(f'{func.__name__}\n')
            fp.write(f'{func.__qualname__}\n')
        return func(*args, **kwargs)

    return inner


def copy_file(file_name):
    lines = []

    dirname = os.path.dirname(os.path.realpath(file_name))
    lines.append(f'import sys\n')
    lines.append(f'sys.path.append("{dirname}")\n\n')

    lines.append(inspect.getsource(decorator_fun))

    with open(file_name) as fp:
        for line in fp.readlines():
            m = re.match(r'^(\s*)def ', line)
            if m:
                lines.append(f'{m.group(1)}@decorator_fun\n')
            lines.append(line)

    tmp_file = f'/tmp/scavenger.py'
    # tmp_file = f'/home/jmancewicz/bin/python/_tmp_scavenger.py'
    with open(tmp_file, 'w') as fp:
        fp.writelines(lines)

    return tmp_file


def get_defs_and_classes(file_name):
    defs = set()
    classes = set()
    scope = []
    line_numbers = {}
    with open(file_name) as fp:
        for line_number, line in enumerate(fp.readlines()):
            m = re.match(r'^(\s*)(def|class)\s+(\w+)', line)

            if m:
                depth = len(m.group(1)) / 4
                def_class = m.group(2)
                name = m.group(3)

                while len(scope) > depth:
                    scope.pop()

                qual_name = '.'.join(scope + [name])

                if def_class == 'def':
                    defs.add(qual_name)
                    scope.append(f'{m.group(3)}.<locals>')
                else:
                    classes.add(qual_name)
                    scope.append(m.group(3))

                line_numbers[qual_name] = line_number
    return defs, classes, line_numbers


def get_used(file_name):
    used = set()
    with open(file_name) as fp:
        for line in fp.readlines():
            used.add(line.strip('\n'))
    return used


def banner(text):
    text = f' {text} '
    text_width = len(text)
    width = 80
    left = (width - text_width) // 2
    right = width - left - text_width
    return f'{"#" * left}{text}{"#" * right}'


def main():
    script = sys.argv[1]
    args = sys.argv[2:]

    if os.path.exists(scavenger_file_name):
        os.unlink(scavenger_file_name)

    tmp_file = copy_file(script)
    status = os.system(f'python3 {tmp_file} {" ".join(args)}')
    if status:
        print(f'Execution exited with error code {status}')
        return

    defs, classes, line_numbers = get_defs_and_classes(script)
    used = get_used(scavenger_file_name)
    used.update(set([x.split('.')[0] for x in used]))
    unused = defs.difference(used)

    print(banner('defs'))
    print('\n'.join(defs))

    print(banner('used'))
    print('\n'.join(used))

    print(banner('unused'))
    print('\n'.join(unused))

    with open(script) as fp:
        lines = fp.readlines()

    for item in unused:
        line_number = line_numbers[item]
        print(line_number)
        lines[line_number] = lines[line_number][:-1] + ' # TODO: Unused\n'

    # with open(script, 'w') as fp:
    #     fp.writelines(lines)


if __name__ == '__main__':
    main()
