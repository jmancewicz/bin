#!/usr/bin/env python3

import subprocess
import sys
import re


def fix_file(filename):
    print(filename)
    lines = ''
    any_changes = False
    with open(filename) as fp:
        for line_num, line in enumerate(fp.readlines()):
            line = line.strip('\n')
            # print(line)

            # Replace for .* i < name.size() - 1 with long(name.size()) - 1
            m = re.search(r'(.*\bfor\b.*\w+)(\s*<\s*\w+\.size\(\))(\s*-\s*)(\d+)(\s*;.*)',
                          line)
            if m:
                # for i in range(1, m.lastindex + 1):
                #     print(i, m.group(i))
                new_line = f'{m.group(1)} + {m.group(4)}{m.group(2)}{m.group(5)}'
                print(line)
                print(new_line)
                change = input('Change? (Y/n)')
                if change != 'n':
                    line = new_line + '\n'
                    any_changes = True

            # Replace for .* name.size() - 1 with long(name.size()) - 1q
            m = re.search(r'(.*\bfor\b.*\w+\s*=\s*)(\w+\.size\(\))(\s*-\s*\d+\s*;.*)',
                          line)
            if m:
                # for i in range(1, m.lastindex + 1):
                #     print(i, m.group(i))
                new_line = f'{m.group(1)}long({m.group(2)}){m.group(3)}'
                print(line)
                print(new_line)
                change = input('Change? (Y/n)')
                if change != 'n':
                    line = new_line + '\n'
                    any_changes = True

            lines += line + '\n'

            m = re.search(r'.*\bfor\b.*\w+\.size\(\)\s*-\s*\d+\s*;.*', line)
            if m:
                print(f'NOT MATCHED {line_num + 1}: {line}')

    if any_changes:
        with open(filename, 'w') as fp:
            fp.write(lines)


if len(sys.argv) > 1:
    files = sys.argv[1:]
else:
    r1 = r'(.*\bfor\b.*\w+)(\s*<\s*\w+\.size\(\))(\s*-\s*)(\d+)(\s*;.*)'
    r2 = r'.*\bfor\b.*\w+\.size\(\)\s*-\s*\d+\s*;.*'

    output = subprocess.check_output(['git', 'grep', '-Pl', r2]).decode("utf-8")
    files = output.split('\n')
    files = [f for f in files if len(f.strip(' ')) > 0]

for arg in files:
    fix_file(arg)
