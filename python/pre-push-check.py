#!/usr/bin/env python3
"""
Checks to run before pushing to gitlab.
"""

import subprocess
import re
import os
import readchar
import toml
import sys
from termcolor import colored

PIPE = subprocess.PIPE


def main(exts=[]):
    files = get_changed_files()
    exts += get_extensions_from_files(files)
    exts = list(set(exts))

    error = 0
    warning = 0
    error += check_icons_exist(exts)
    error += check_previews_exist(exts)
    warning += check_readmes_updated(exts, files)
    warning += check_changelogs_updated(exts, files)

    error += check_extension_exists(exts)
    error += check_extension_keys(exts)

    if error:
        print(f'There were {error} errors.')
    if warning:
        print(f'There were {warning} warnings.')
    exit(error)


def check_icons_exist(exts) -> int:
    error = 0
    for ext in exts:
        file = f'source/extensions/{ext}/data/icon.png'
        error += check_file_exists(ext, file)
    return error


def check_previews_exist(exts) -> int:
    error = 0
    for ext in exts:
        file = f'source/extensions/{ext}/data/preview.png'
        error += check_file_exists(ext, file)
    return error


def check_readmes_updated(exts, files) -> int:
    warning = 0
    for ext in exts:
        file = f'source/extensions/{ext}/docs/README.md'
        warning += check_file_in_files(ext, file, files)
    return warning


def check_changelogs_updated(exts, files) -> int:
    warning = 0
    for ext in exts:
        file = f'source/extensions/{ext}/docs/CHANGELOG.md'
        warning += check_file_in_files(ext, file, files)
    return warning


def check_extension_exists(exts) -> int:
    error = 0
    for ext in exts:
        file = f'source/extensions/{ext}/config/extension.toml'
        error += check_file_exists(ext, file)
    return error


def check_extension_keys(exts) -> int:
    required = {
        'version': '101.0.0',
        'title': 'TODO: add title',
        'category': 'Graph',
        'readme': 'docs/README.md',
        'changelog': 'docs/CHANGELOG.md',
        'preview_image': 'data/preview.png',
        'icon': 'data/icon.png',
        'description': 'TODO: add description',
        'repository': 'https://gitlab-master.nvidia.com/omniverse/kit',
        'keywords': ["kit", "omnigraph", "nodes"],
        'authors': [f'{get_git_config("user.name")} <{get_git_config("user.email")}>']
    }

    def quote(item):
        if type(item) == str:
            return f'"{item}"'
        return item

    error = 0
    for ext in exts:
        ext_error = 0
        file = f'source/extensions/{ext}/config/extension.toml'
        toml_file = toml.load(file)
        package = toml_file['package']
        print(sorted(package.keys()))
        for key in required.keys():
            if key not in package.keys():
                print(colored(f'    Key {key} missing from extension.', 'red'))
                print(f'{key} = {quote(required[key])}'.replace("'", '"'))
                ext_error += 1
        if ext_error:
            ask_to_edit(file)
        error += ext_error
    return error


def check_file_exists(ext, file) -> int:
    if not os.path.exists(file):
        print(colored(f'File {file} missing for extension {ext}.', 'red'))
        return 1
    return 0


def check_file_in_files(ext, file, files) -> int:
    if file not in files:
        print(colored(f'File {file} not changed for extension {ext}.', 'yellow'))
        ask_to_edit(file)
        return 1
    return 0


def ask_to_edit(file):
    print(f'    Would you like to edit {file} y/N')
    ch = get_char()
    if ch == 'y' or ch == 'Y':
        edit_file(file)


def get_char():
    try:
        ch = readchar.readchar()
    except Exception as e:
        ch = 'n'
    return ch


def get_extensions_from_files(files) -> list:
    exts = set()
    for file in files:
        m = re.match(r'source/extensions/(omni.anim.\w+)/', file)
        if m:
            exts.add(m.group(1))
    return list(exts)


def get_changed_files():
    process = subprocess.Popen(['git', 'diff', '--name-only', 'origin/main'], stdout=PIPE,
                               stderr=PIPE)
    stdout, stderr = process.communicate()
    files = stdout.decode().split('\n')
    files = [f for f in files if len(f) > 2]
    return files


def get_git_config(item):
    process = subprocess.Popen(['git', 'config', '--get', item], stdout=PIPE, stderr=PIPE)
    stdout, stderr = process.communicate()
    result = stdout.decode().split('\n')
    return result[0]


def edit_file(file):
    process = subprocess.Popen(['emacs', file], stdout=PIPE, stderr=PIPE)
    process.communicate()


# main(['omni.anim.deltaMush', 'omni.anim.homes', 'omni.anim.magnet', ])
main()
