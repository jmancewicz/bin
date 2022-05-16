#!/usr/bin/env python3
"""
Checks to run before pushing to gitlab.
"""

import json
import os
import re
import subprocess
from typing import List

import readchar
import toml
from termcolor import colored

PIPE = subprocess.PIPE


def main(exts=[]):
    reference_branch, comment, user = get_likely_reference_branch()
    print(f'Comparing to branch {colored(reference_branch, "green")} {comment} {user}.')

    files = get_changed_files(reference_branch)
    files = list(filter(lambda line: '/gen/' not in line, files))

    print('\n    '.join(files))

    list_ogn_changes(reference_branch)

    exts += get_extensions_from_files(files)
    exts = list(set(exts))

    error = 0
    warning = 0
    check_versions_bumped(exts, reference_branch)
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
        file = get_extension_file(ext)
        toml_file = toml.load(file)
        package = toml_file['package']
        # print(sorted(package.keys()))
        for key in required.keys():
            if key not in package.keys():
                print(colored(f'    Key {key} missing from extension.', 'red'))
                print(f'{key} = {quote(required[key])}'.replace("'", '"'))
                ext_error += 1
        if ext_error:
            ask_to_edit(file)
        error += ext_error
    return error


def check_versions_bumped(exts, reference_branch):
    error = 0
    for ext in exts:
        error += check_version_bumped(ext, reference_branch)
    return error


def parse_version(version):
    return re.match(r'(\d+)\.(\d+)\.(\d+)', version).groups()


def check_version_bumped(ext, reference_branch):
    file = get_extension_file(ext)

    old = get_file_text(reference_branch, file)
    old = toml.loads(old)
    if 'package' not in old.keys():
        return False

    old_version = old['package']['version']

    new = get_file_text('HEAD', file)
    new = toml.loads(new)
    new_version = new['package']['version']

    if new_version == old_version:
        print(colored(f'Version in {file} is not updated ({old_version}) ({new_version}).', 'red'))
        ask_to_bump(file, new_version)
        return True
    else:
        print(f'Version for {ext} from {old_version} to {new_version}.')
    return False


def get_file_text(branch, file):
    text = exec_command(['git', 'show', f'{branch}:{file}'])
    text = '\n'.join(text)
    return text


def get_extension_file(ext):
    file = f'source/extensions/{ext}/config/extension.toml'
    return file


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
    if ch.lower() == 'y':
        edit_file(file)


def ask_to_bump(file, version):
    print(f'    Would you like to bump {file} {version} m/t/N')
    ch = get_char()
    if ch.lower() in ['m', 't']:
        bump_version(file, version, ch)


def bump_version(file, version, which):
    index = 1 if which == 'm' else 2
    new_version = [int(x) for x in version.split('.')]
    new_version[index] += 1
    new_version = [str(x) for x in new_version]
    new_version = '.'.join(new_version)

    with open(file) as fp:
        print(f'Bump {version} to {new_version}.')
        text = fp.read()
        text = text.replace(version, new_version)
    with open(file, 'w') as fp:
        fp.write(text)


def get_char():
    try:
        ch = readchar.readchar()
    except Exception as e:
        ch = 'n'
    return ch


def get_extensions_from_files(files) -> list:
    exts = set()
    for file in files:
        m = re.match(r'source/extensions/(omni\.[^/]+)/', file)
        if m:
            exts.add(m.group(1))
    return list(exts)


def get_changed_files(reference_branch):
    return exec_command(['git', 'diff', '--name-only', reference_branch])


def get_user_name():
    return exec_command(['git', 'config', '--get', 'user.name'])[0]


def get_likely_reference_branch():
    output = exec_command(['git', 'log', '--graph', '--abbrev-commit',
                           '--pretty=format:"%h -%d %s <%an>"'])
    user_name = get_user_name()

    for line in output:

        m = re.match(r'^\* +"([\da-f]+) - +(.+)<(.+)>', line)
        if m:
            current_branch, comment, current_user_name = m.groups()

            # Return if commit is a Merge
            if comment.startswith('Merge branch'):
                return current_branch, comment, user_name

            # Return if user changes
            if current_user_name != user_name:
                return current_branch, comment, user_name

    assert False


def exec_command(command: List) -> List:
    process = subprocess.Popen(command, stdout=PIPE, stderr=PIPE)
    stdout, stderr = process.communicate()
    output = stdout.decode().split('\n')
    output = [f for f in output if len(f) > 0]
    return output


def flatten_json(y):
    out = []
    sep = ':'

    def flatten(x, name=''):
        if type(x) is tuple:
            assert len(x) == 2
            flatten(x[1], name + x[0] + sep)

        elif type(x) is dict:
            for a in x:
                flatten(x[a], name + a + sep)
        elif isinstance(x, list):
            i = 0
            for a in x:
                # flatten(a, name + str(i) + sep)
                flatten(a, name + sep)
                i += 1
        else:
            out.append(f'{name} = {x}')

    flatten(y)
    return out


def diff(old, new):
    removed = set(old) - set(new)
    added = set(new) - set(old)

    changed = [f'+ {x}' for x in added] + [f'- {x}' for x in removed]

    changed = sorted(changed, key=lambda x: x[1:])

    for change in changed:
        color = 'green' if change.startswith('+') else 'red'
        print(colored(change, color))

    return len(changed) > 0


def list_ogn_changes(reference_branch) -> bool:
    ogn_files = exec_command(['git', 'diff', '--name-only', reference_branch, '*.ogn'])
    changed = False
    for ogn_file in ogn_files:
        old = get_file_text(reference_branch, ogn_file)
        if len(old) == 0:
            return True
        old = json.loads(old)
        old = flatten_json(old)

        new = get_file_text('HEAD', ogn_file)
        new = json.loads(new)
        new = flatten_json(new)

        if diff(old, new):
            changed = True
    return changed


def get_git_config(item):
    process = subprocess.Popen(['git', 'config', '--get', item], stdout=PIPE, stderr=PIPE)
    stdout, stderr = process.communicate()
    result = stdout.decode().split('\n')
    return result[0]


def edit_file(file):
    process = subprocess.Popen(['emacs', file], stdout=PIPE, stderr=PIPE)
    process.communicate()


# main(['omni.anim.deltaMush', 'omni.anim.prox', 'omni.anim.magnet', ])
main(['omni.anim.prox'])
# main()
