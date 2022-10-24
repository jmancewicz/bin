#!/usr/bin/env python3
import sys


def main(func_name):
    src = '/home/jmancewicz/bin/python/pre_push_check.py'
    dst = '/work/dev/rigging-operators/git_hooks/pre-push.py'
    with open(src) as fp:
        lines = fp.readlines()
        in_def = False
        def_lines = []
        for line in lines:
            if line[0].isalnum():
                in_def = False

            if line.startswith(f'def {func_name}('):
                in_def = True

            if in_def:
                def_lines.append(line)

    # print(''.join(def_lines))

    with open(dst) as fp:
        lines = fp.readlines()
        out_lines = []
        for line in lines:
            if line.startswith(f'def exec_command('):
                out_lines.extend(def_lines)
            out_lines.append(line)

    # print(''.join(out_lines))

    with open(dst, 'w') as fp:
        fp.writelines(out_lines)


if __name__ == '__main__':
    main(sys.argv[1])
