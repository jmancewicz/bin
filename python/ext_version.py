#!/usr/bin/env python3
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

import toml
from termcolor import colored

from extension_utils import get_extensions, get_extension_file, get_changelog_file

required_keys = ['authors', 'category', 'changelog', 'description', 'icon', 'keywords',
                 'preview_image', 'readme', 'repository', 'title', 'version']
optional_keys = ['target']
all_keys = sorted(required_keys + optional_keys)
list_choices = ['all'] + all_keys


def expand_list_choices():
    # sys.argv = list(str(c).lower() for c in sys.argv[0:])
    i = None
    if '-l' in sys.argv:
        i = sys.argv.index('-l')
    if '--list' in sys.argv:
        i = sys.argv.index('--list')
    if i is None:
        return
    v = sys.argv[i + 1]
    match = [c for c in list_choices if c.startswith(v)]
    if len(match) == 0:
        return
    elif len(match) == 1:
        sys.argv[i + 1] = match[0]
    else:
        print(f'Too many matches {match}')


expand_list_choices()

parser = argparse.ArgumentParser(description='sort libs depending on symbols')
parser.add_argument('extensions', type=str, nargs='*', help='extension names')
parser.add_argument('-b', '--bump', type=str, help='bump the version for the extension',
                    choices=['major', 'minor', 'tiny'])
parser.add_argument('-l', '--list', type=str, help='list attributes', nargs='?', const='all',
                    choices=list_choices)
parser.add_argument('-e', '--edit', action='store_true', help='edit extension.toml')
parser.add_argument('-z', '--zero-buffer', action='store_true', help='zero buffer dates in '
                                                                     'changelogs')
parser.add_argument('-v', '--verify', action='store_true', help='verify the keys in extension.toml')
parser.add_argument('-r', '--renamed-nodes', action='store_true', help='Use node name changes in '
                                                                       'CHANGELOG.md')

args = parser.parse_args()


def main():
    extensions = get_extensions(args.extensions)
    print('e', args.extensions)
    print('e', extensions)
    extensions = sorted(extensions)
    if args.bump:
        for extension in extensions:
            version = bump_changelog(extension, args.bump, args.renamed_nodes)
            print('v', version)
            bump_extension(extension, version)

    if args.list:
        max_len = max([len(e) for e in extensions])
        for extension in extensions:
            list_extension(extension, args.list, max_len)

    if args.verify:
        for extension in extensions:
            verify_extension(extension)

    if args.zero_buffer:
        for extension in extensions:
            buffer_changelog_dates(extension)

    if args.edit:
        files = [get_extension_file(e) for e in extensions]
        subprocess.call(['emacs'] + files)


def verify_extension(extension):
    file = get_extension_file(extension)

    if not os.path.exists(file):
        print(colored(f'Error: extension {extension} file is missing {file}', 'red'))
        return

    with open(file) as fp:
        data = toml.load(fp)

    package_keys = set(data['package'].keys())
    extra_keys = package_keys.difference(all_keys)
    missing_keys = set(required_keys).difference(package_keys)

    for key in missing_keys:
        print(colored(f'{file} is missing key {key}', 'red'))
    for key in extra_keys:
        print(colored(f'{file} has unrecognized key {key}', 'orange'))


def list_extension(extension, ls, max_len):
    file = get_extension_file(extension)

    if not os.path.exists(file):
        print(colored(f'Error: extension {extension} file is missing {file}', 'red'))
        return

    with open(file) as fp:
        data = toml.load(fp)

    if ls == 'all':
        print(json.dumps(data, indent=4, sort_keys=True))
        # print(toml.dumps(data))
    else:
        if ls not in data['package'].keys():
            print(colored(f'{ls} not found in package in {file}', 'red'))
        else:
            delta = max_len - len(extension)
            lead = f'{" " * delta}{extension}:{ls} => '
            text = data["package"][ls]
            indent = ' ' * len(lead)
            text = text.replace('\n', '\n' + indent)
            print(f'{lead}{colored(text, "green")}')


def bump_changelog(extension, bump, renamed_nodes):
    file = get_changelog_file(extension)
    lines = read_lines(file)
    version = '101.0.0'
    i = 0
    for i, line in enumerate(lines):
        m = re.match(r'^#+\s+\[(\d+)\.(\d+)\.(\d+)]\s+-\s+\d{4}-\d{2}-\d{2}', line)
        if m:
            major, minor, tiny = m.groups()
            major, minor, tiny = bump_version(major, minor, tiny, bump)
            today = datetime.date.today()
            date_str = today.strftime("%Y-%m-%d")
            version = f'{major}.{minor}.{tiny}'
            change = f'## [{version}] - {date_str}\n### Changed\n'

            if renamed_nodes:
                change += f'{get_renamed_nodes(extension)}\n'
            else:
                change += '- TODO: add change\n\n'

            lines.insert(i, change)
            break
    write_lines(file, lines)
    if not renamed_nodes:
        subprocess.call(['emacs', f'+{i + 3}', file])
    return version


def get_renamed_nodes(extension):
    dirname = os.path.join('source/extensions', extension)
    process = subprocess.Popen(['git', 'diff', '-U0', 'origin/main', '*.ogn'], cwd=dirname,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    stdout, stderr = process.communicate()
    output = stdout.decode('utf-8').strip('\n').split('\n')

    changes = {}
    current_key = ''
    for line in output:
        m = re.match(r'^-.*"(omni[.\w]+)"', line)
        if m:
            current_key = m.group(1)
        m = re.match(r'^\+.*"(omni[.\w]+)"', line)
        if m:
            changes[current_key] = m.group(1)

    change_list = ''
    for key in sorted(changes.keys()):
        change_list += f'- Rename {key} to {changes[key]}\n'

    assert len(change_list) > 0

    return change_list


def buffer_changelog_dates(extension):
    file = get_changelog_file(extension)

    if file is None:
        return

    if not os.path.exists(file):
        print(f'File not found: {file}')
        return

    lines = read_lines(file)
    for i in range(len(lines)):
        m = re.match(r'^#+\s+\[(\d+)\.(\d+)\.(\d+)]\s+-\s+(\d{4})-(\d{1,2})-(\d{1,2})', lines[i])
        if m:
            original_line = lines[i]
            lines[i] = re.sub(r'-(\d)\b', r'-0\1', lines[i])

            if original_line != lines[i]:
                print(original_line, end='')
                print(lines[i])
    write_lines(file, lines)


def bump_extension(extension, version):
    file = get_extension_file(extension)
    lines = read_lines(file)
    for i, line in enumerate(lines):
        m = re.match(r'version\s*=\s*"\d+\.\d+\.\d+"', line)
        if m:
            lines[i] = f'version = "{version}"\n'
            break
    write_lines(file, lines)


def bump_version(major, minor, tiny, bump):
    if bump == 'major':
        return int(major) + 1, 0, 0
    if bump == 'minor':
        return int(major), int(minor) + 1, 0
    if bump == 'tiny':
        return int(major), int(minor), int(tiny) + 1


def read_lines(file):
    with open(file) as fp:
        return fp.readlines()


def write_lines(file, lines):
    with open(file, 'w') as fp:
        return fp.writelines(lines)


main()
