#!/usr/bin/env python3
from datetime import date
import argparse
import subprocess
import json
import os
import re
import toml
import sys
from termcolor import colored

required_keys = ['authors', 'category', 'changelog', 'description', 'icon', 'keywords',
                 'preview_image', 'readme', 'repository', 'title', 'version']
optional_keys = ['target']
all_keys = sorted(required_keys + optional_keys)
list_choices = ['all'] + all_keys


def expand_list_choices():
    sys.argv = list(str(c).lower() for c in sys.argv[0:])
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
parser.add_argument('-v', '--verify', action='store_true', help='verify the keys in extension.toml')

args = parser.parse_args()


def main():
    extensions = get_extensions(args.extensions)
    if args.bump:
        for extension in extensions:
            version = bump_changelog(extension, args.bump)
            bump_extension(extension, version)

    if args.list:
        max_len = max([len(e) for e in extensions])
        for extension in extensions:
            list_extension(extension, args.list, max_len)

    if args.verify:
        for extension in extensions:
            verify_extension(extension)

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


def bump_changelog(extension, bump):
    file = get_changelog_file(extension)
    lines = read_lines(file)
    version = '101.0.0'
    i = 0
    for i, line in enumerate(lines):
        m = re.match(r'^#+\s+\[(\d+)\.(\d+)\.(\d+)]\s+-\s+\d{4}-\d{2}-\d{2}', line)
        if m:
            major, minor, tiny = m.groups()
            major, minor, tiny = bump_version(major, minor, tiny, bump)
            today = date.today()
            date_str = today.strftime("%Y-%m-%d")
            version = f'{major}.{minor}.{tiny}'
            change = f'## [{version}] - {date_str}\n### Changed\n- TODO: add change\n\n'
            lines.insert(i, change)
            break
    write_lines(file, lines)
    subprocess.call(['emacs', f'+{i + 3}', file])
    return version


def get_changelog_file(extension):
    file = f'source/extensions/{extension}/docs/CHANGELOG.md'
    return file


def bump_extension(extension, version):
    file = get_extension_file(extension)
    lines = read_lines(file)
    for i, line in enumerate(lines):
        m = re.match(r'version\s*=\s*"\d+\.\d+\.\d+"', line)
        if m:
            lines[i] = f'version = "{version}"\n'
            break
    write_lines(file, lines)


def get_extension_file(extension):
    file = f'source/extensions/{extension}/config/extension.toml'
    return file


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


def get_extensions(extensions):
    pfx = 'omni.anim'
    dirs = get_all_extensions()
    output = set()
    for extension in extensions:
        for directory in dirs:
            output = output.union(re.findall(fr'({pfx}\.\w*{extension}\w*)', directory))
    output = sorted(output)
    return output


# def get_extension(extension):
#     if '.' not in extension:
#         dirs = get_all_extensions()
#
#         extension_pfx = 'omni.anim'
#         extension = f'{extension_pfx}.{extension}'
#     return extension


def get_all_extensions():
    extension_pfx = 'omni.anim'
    dirs = os.listdir('source/extensions')
    dirs = [d for d in dirs if d.startswith(extension_pfx)]
    return dirs


main()
