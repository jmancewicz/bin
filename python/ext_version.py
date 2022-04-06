#!/usr/bin/env python3
import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys

import toml
from termcolor import colored

from extension_utils import get_extension_file, get_changelog_file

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

# parser.add_argument('-a', '--added', type=str, help='What was added', action='append')
# parser.add_argument('-c', '--changed', type=str, help='What was changed', action='append')
# parser.add_argument('-f', '--fixed', type=str, help='What was fixed', action='append')
parser.add_argument('-a', '--added', type=str, help='What was added', nargs='*')
parser.add_argument('-c', '--changed', type=str, help='What was changed', nargs='*')
parser.add_argument('-f', '--fixed', type=str, help='What was fixed', nargs='*')

args = parser.parse_args()


def main():
    # extensions = get_extensions(args.extensions)
    extensions = args.extensions

    ext_dir = 'source/extensions/'
    extensions = [ext.replace(ext_dir, '') for e in extensions for ext in glob.glob(f'{ext_dir}{e}')]
    print(extensions)
    extensions = list(set(extensions))

    extensions = sorted(extensions)
    if args.bump:
        for extension in extensions:
            version = bump_changelog(extension, args.bump, args.added, args.changed, args.fixed)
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


def bump_changelog(extension, bump, added, changed, fixed):
    def add_comments(item_type, items):
        change = ''
        if items:
            change += f'### {item_type}\n'
            for item in items:
                change += f'- {item}\n'
            change += '\n'
        return change

    file = get_changelog_file(extension)
    lines = read_lines(file)
    version = '101.0.0'
    comments = ''
    i = 0
    for i, line in enumerate(lines):
        m = re.match(r'^#+\s+\[(\d+)\.(\d+)\.(\d+)]\s+-\s+\d{4}-\d{2}-\d{2}', line)
        if m:
            major, minor, tiny = m.groups()
            print(f'{major}.{minor}.{tiny}', end=" => ")
            major, minor, tiny = bump_version(major, minor, tiny, bump)
            major = 102
            print(f'{major}.{minor}.{tiny}')
            today = datetime.date.today()
            date_str = today.strftime("%Y-%m-%d")
            version = f'{major}.{minor}.{tiny}'
            version_text = f'## [{version}] - {date_str}\n'

            comments += add_comments('Added', added)
            comments += add_comments('Changed', changed)
            comments += add_comments('Fixed', fixed)

            if len(comments) == 0:
                comments += '### Changed\n- TODO: add change\n\n'

            lines.insert(i, version_text + comments)
            break
    write_lines(file, lines)
    if len(comments) == 0:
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
    print(lines)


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
