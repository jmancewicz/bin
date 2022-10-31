#!/usr/bin/env python3

import difflib
import sys
import re


def group(lines, suffix):
    pre = []
    grouped = []
    post = []

    for line in lines:
        if line.endswith(suffix):
            grouped.append(line)
        elif len(grouped) == 0:
            pre.append(line)
        else:
            post.append(line)

    grouped = sorted(grouped)
    return pre + grouped + post


def clean(lines):
    # lines = lines[:100]
    lines = [line.strip('\n') for line in lines]

    for line in lines:
        # 2022-10-25T10-05-39
        line = re.sub(r'\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}', '[[timestamp]]', line)

        # /tmp/tmp9dzjrzks/repo_test_context.json
        line = re.sub(r'/tmp/[\w.]+/', '[[tmp-file]]', line)

        # || [0.111s]
        line = re.sub(r'\[\s*\d+.\d+s]', '[[time]]', line)

        # || [0,111ms]
        line = re.sub(r'\[\s*[\d,]+ms]', '[[time]]', line)

        # id: 128685824
        line = re.sub(r'\bid: \d+', 'id: [[id]]', line)

        # || 2022-10-25 17:01:13 [508ms]
        line = re.sub(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},?\d*', '[[timestamp]]', line)

        yield line


def group_startup_and_shutdown(lines):
    lines = group(lines, 'startup')
    lines = group(lines, 'shutdown')
    return lines


def diff(left, right):
    print(left, right)
    with open(left) as f1:
        f1_text = f1.readlines()
    with open(right) as f2:
        f2_text = f2.readlines()

    f1_text = list(clean(lines=f1_text))
    f2_text = list(clean(lines=f2_text))

    f1_text = group_startup_and_shutdown(lines=f1_text)
    f2_text = group_startup_and_shutdown(lines=f2_text)

    # Find and print the diff:
    for line in difflib.unified_diff(f1_text, f2_text, fromfile=left, tofile=right):
        print(line)

    with open(left + '.diff', 'w') as f1:
        f1.write('\n'.join(f1_text))
    with open(right + '.diff', 'w') as f2:
        f2.write('\n'.join(f2_text))


if __name__ == '__main__':
    diff(sys.argv[1], sys.argv[2])
