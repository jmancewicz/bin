#!/usr/bin/env python3
"""
Checks to run before pushing to gitlab.
"""

import json
import os
import re
import subprocess
import datetime
from typing import List

import readchar
import toml
import numpy as np
from termcolor import colored
from art import text2art

PIPE = subprocess.PIPE


def get_git_root():
    return subprocess.check_output(['git', 'rev-parse', '--show-toplevel']).decode().strip()


GIT_ROOT = get_git_root()


def get_full_path(path):
    return os.path.join(GIT_ROOT, path)


def get_full_paths(paths):
    return [get_full_path(path) for path in paths]


def check_file_ends_with_single_newline(filename):
    with open(filename, 'rb') as f:
        lines = f.readlines()
        if len(lines) == 0:
            return 0

        line = lines[-1].decode()
        if line == "\n":
            print(f'{filename} ends with multiple newlines.')
            return 1

        if line[-1] != "\n":
            print(f'{filename} does not end with a newline. {line} <{line[-1]}>')
            return 1
        return 0


def check_files_end_with_single_newline(files):
    count = 0
    for file in files:
        if not file.endswith('.png'):
            count += check_file_ends_with_single_newline(file)
    return count


def main(exts=()):
    error, warning = 0, 0

    branches = get_likely_reference_branch()
    reference_branch = branches[-1]['sha']
    comment = branches[-1]['comment']
    user = branches[-1]['user']
    comments = make_changelog_comments(branches)

    print(f'Comparing to branch {colored(reference_branch, "green")} {comment} {user}.')

    files = get_changed_files(reference_branch)
    files = get_full_paths(files)

    error += check_files_end_with_single_newline(files)

    files = list(filter(lambda line: '/gen/' not in line, files))

    list_ogn_changes(reference_branch)

    exts += get_extensions_from_files(files)
    exts = [e for e in exts if 'fabric' not in e]
    exts = list(sorted(set(exts)))
    print('    Extensions: ' + ', '.join(exts))
    for ext in exts:
        print('')
        if not os.path.exists(f'source/extensions/{ext}'):
            print(text2art(f'{ext} is removed'))
            continue

        print(text2art(ext))

        ext_files = list(filter(lambda x: f'source/extensions/{ext}/' in x, files))
        print('    ' + '\n    '.join(ext_files))

        error += check_commit_has_jira_issue()

        error += check_version_bumped(ext, reference_branch)
        error += check_icon_exist(ext)
        error += check_preview_exist(ext)
        error += check_changelog_version(ext, comments)
        warning += check_readme_updated(ext, files, reference_branch)
        # warning += check_changelog_updated(ext, files)

        error += check_extension_exists(ext)
        error += check_extension_keys(ext)

    if error:
        print(f'There were {error} errors.')
    else:
        print(f'There were no errors.')
    if warning:
        print(f'There were {warning} warnings.')
    else:
        print(f'There were no warnings.')

    exit(error)


def make_changelog_comments(branches):
    comments = [clean_up_comment(b['comment']) for b in branches[-2::-1]]
    comments = list(filter(lambda line: not line.startswith('- --'), comments))
    comments = '\n'.join(comments)
    return comments


def clean_up_comment(comment):
    comment = re.sub(r'\([^()]*\)\s*', '', comment)
    comment = re.sub(r'^OM-\d+', '', comment)
    comment = comment.strip(' ')
    return f'- {comment}'


def check_commit_has_jira_issue():
    comment = exec_command(['git', 'log', '--format=%s', '-n1'])
    comment = '\n'.join(comment)

    branch = exec_command(['git', 'rev-parse', '--abbrev-ref', 'HEAD'])
    branch = '\n'.join(branch)

    m = re.match(r'(OM-\d{5,})', comment)
    if m:
        return 0

    m = re.match(r'(OM-\d{5,})', branch)
    if not m:
        print(colored(f'Branch "{branch}" does not have jira prefix', 'red'))
        return 1
    key = m.group(1)
    print(key)

    new_comment = f'{key} {comment}'
    exec_command(['git', 'commit', '--amend', '-m', new_comment])
    print(colored(f'Adding jira issue to comment {new_comment}', 'green'))
    return 0


def get_git_file(file_name):
    files = exec_command(['git', 'ls-files'])
    for file in files:
        if file.endswith(file_name):
            return file

    return None


def check_changelog_version(ext, comments):
    file_name = get_extension_file_name(ext)
    ext_version = get_version_from_extension_file('HEAD', file_name)
    file_name = f'source/extensions/{ext}/docs/CHANGELOG.md'
    file_name = get_git_file(file_name)
    log_versions = get_versions_from_changelog('HEAD', file_name)

    error = 0
    today_date = get_today_date()
    if ext_version not in log_versions.keys():
        print(colored(f'Version {ext_version} missing for extension {ext}.', 'red'))
        ask_add_changelog_entry(file_name, ext_version, today_date, comments)
        error += 1
    elif log_versions[ext_version] != today_date:
        ask_update_changelog_date(file_name, ext_version, today_date)
        error += 1
    return error


def update_changelog_date(file_name, ext_version, today_date):
    with open(file_name) as fp:
        text = fp.read()
    text = re.sub(fr'##\s*\[{ext_version}]\s*-\s*\d+-\d+-\d+',
                  fr'## [{ext_version}] - {today_date}', text)
    with open(file_name, 'w') as fp:
        fp.write(text)


def ask_update_changelog_date(file_name, ext_version, today_date):
    ch = get_char(
        f'Would you like to update the date to today for version {ext_version} in {file_name}',
        'Yes/no/quit')
    if ch == 'q':
        exit(1)
    if ch == 'y':
        update_changelog_date(file_name, ext_version, today_date)


def add_changelog_entry(file_name, ext_version, today_date, comments):
    print(file_name)
    with open(file_name) as fp:
        text = fp.read()
    text = re.sub(fr'(##\s*\[\d+\.\d+\.\d+]\s*-\s*\d+-\d+-\d+)',
                  fr'## [{ext_version}] - {today_date}\n'
                  fr'### Changed\n{comments}\n\n\1', text, count=1)

    with open(file_name, 'w') as fp:
        fp.write(text)


def ask_add_changelog_entry(file_name, ext_version, today_date, comments):
    ch = get_char(f'Would you like to edit the entry for version {ext_version} in '
                  f'{file_name}', 'yes/No/quit')

    if ch == 'q':
        exit(1)
    add_changelog_entry(file_name, ext_version, today_date, comments)
    if ch == 'y':
        edit_file_name(file_name)


def get_today_date():
    today = datetime.date.today()
    date_str = today.strftime("%Y-%m-%d")
    return date_str


def check_icon_exist(ext) -> int:
    file_names = [
        f'source/extensions/{ext}/data/icon.png',
        f'source/extensions/{ext}/data/icon.svg'
    ]

    # file_names = [get_git_file(f) for f in file_names if get_git_file(f) is not None]

    error = check_file_name_exists(ext, file_names)
    return error


def check_preview_exist(ext) -> int:
    file_name = f'source/extensions/{ext}/data/preview.png'
    # file_name = get_git_file(file_name)
    error = check_file_name_exists(ext, file_name)
    return error


def split_version(version):
    if version is None:
        return None
    output = [int(x) for x in version.split('.')]
    assert len(output) == 3
    return np.array(output)


def compare_versions(old_version, new_version):
    old_ver = split_version(old_version)
    new_ver = split_version(new_version)

    if old_ver is None or new_ver is None:
        return 'single'

    signs = np.sign(new_ver - old_ver)
    for sign, version in zip(signs, ('big', 'little', 'tiny')):
        if sign == -1:
            print(colored(f'    Version regression from {old_version} to {new_version}.', 'red'))
            assert False
        if sign == 1:
            return version
    return 'same'


def check_readme_updated(ext, files, reference_branch) -> int:
    old_version, new_version = get_versions(ext, reference_branch)
    version_change = compare_versions(old_version, new_version)
    ask_edit = version_change in ('big', 'little', 'tiny')

    file_name = f'source/extensions/{ext}/docs/README.md'
    file_name = get_git_file(file_name)
    warning = check_file_name_in_files(ext, file_name, files, ask_edit)
    return warning


def check_changelog_updated(ext, files) -> int:
    file_name = f'source/extensions/{ext}/docs/CHANGELOG.md'
    file_name = get_git_file(file_name)
    warning = check_file_name_in_files(ext, file_name, files, ask_edit=True)
    return warning


def check_extension_exists(ext) -> int:
    file_name = f'source/extensions/{ext}/config/extension.toml'
    file_name = get_git_file(file_name)
    error = check_file_name_exists(ext, file_name)
    return error


def check_extension_keys(ext) -> int:
    required = {
        'version': '104.0.0',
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
    file_name = get_extension_file_name(ext)
    toml_file_name = toml.load(file_name)
    package = toml_file_name['package']
    for key in required.keys():
        if key not in package.keys():
            print(colored(f'    Key {key} missing from extension.', 'red'))
            print(f'{key} = {quote(required[key])}'.replace("'", '"'))
            error += 1
    if error:
        ask_to_edit(file_name)
    return error


def parse_version(version):
    return re.match(r'(\d+)\.(\d+)\.(\d+)', version).groups()


def get_version_from_extension_file(branch, file_name):
    text = get_file_name_text(branch, file_name)
    try:
        text = toml.loads(text)

    except toml.TomlDecodeError as e:
        print(f"Error reading {file_name}")
        raise e

    if 'package' not in text.keys():
        return None
    version = text['package']['version']
    return version


def get_versions_from_changelog(branch, file_name):
    text = get_file_name_text(branch, file_name)
    versions = re.findall(r'##\s*\[(\d+\.\d+\.\d+)]\s*-\s*(\d+-\d+-\d+)', text)
    versions = dict(versions)
    return versions


def check_version_bumped(ext, reference_branch):
    file_name = get_extension_file_name(ext)

    old_version, new_version = get_versions(ext, reference_branch)

    print(f'Versions {old_version} {new_version}')

    if not old_version:
        return False

    if new_version == old_version:
        print(colored(f'Version in {file_name} is not updated ({old_version}) ({new_version}).',
                      'red'))
        ask_to_bump(file_name, new_version)
        return True
    else:
        print(f'Version for {ext} from {old_version} to {new_version}.')
    return False


def get_versions(ext, reference_branch):
    file_name = get_extension_file_name(ext)
    old_version = get_version_from_extension_file(reference_branch, file_name)
    new_version = get_version_from_extension_file('HEAD', file_name)
    return old_version, new_version


def get_file_name_text(branch, file_name):
    if branch == 'HEAD':
        text = exec_command(['cat', f'{file_name}'])
    else:
        extra = exec_command(['git', 'root', '-r'])
        extra = extra[0] if len(extra) == 1 else ''
        text = exec_command(['git', 'show', f'{branch}:{extra}{file_name}'])
    text = '\n'.join(text)
    return text


def get_extension_file_name(ext):
    file_name = f'source/extensions/{ext}/config/extension.toml'
    file_name = get_git_file(file_name)
    return file_name


def check_file_name_exists(ext, file_names) -> int:
    if isinstance(file_names, str):
        file_names = [file_names]

    if file_names is not None:
        for file_name in file_names:
            if os.path.exists(file_name):
                return 0

    print(colored(f'File name {file_names} missing for extension {ext}.', 'red'))
    return 1


def check_file_name_in_files(ext, file_name, files, ask_edit) -> int:
    if file_name not in files:
        print(colored(f'File name {file_name} not changed for extension {ext}.', 'yellow'))
        if ask_edit:
            ask_to_edit(file_name)
        return 1
    return 0


def ask_to_edit(file_name):
    ch = get_char(f'Would you like to edit {file_name}', 'yes/No/quit')
    if ch == 'q':
        exit(1)
    if ch == 'y':
        edit_file_name(file_name)


def ask_to_bump(file_name, version):
    ch = get_char(f'Would you like to bump {file_name} {version}', 'big/little/tiny/No/quit')
    if ch == 'q':
        exit(1)
    if ch in ['b', 'l', 't']:
        bump_version(file_name, version, ch)


def bump_version(file_name, version, which):
    if which == 'b':
        index = 0
    elif which == 'l':
        index = 1
    else:
        index = 2

    new_version = [int(x) for x in version.split('.')]
    new_version[index] += 1

    for i in range(index + 1, 3):
        new_version[i] = 0
    new_version = [str(x) for x in new_version]
    new_version = '.'.join(new_version)

    with open(file_name) as fp:
        print(f'Bump {version} to {new_version}.')
        text = fp.read()
        text = text.replace(version, new_version)
    with open(file_name, 'w') as fp:
        fp.write(text)


def get_char(text, chars):
    print(f'    {text} {chars}: ', end='', flush=True)
    try:
        ch = readchar.readchar()
    except Exception as e:
        ch = 'n'
    ch = ch.lower()

    default = re.findall(r'\b([A-Z])', chars)
    assert len(default) == 1
    default = default[0].lower()

    chars = re.findall(r'(\w)', chars.lower())
    if ch not in chars:
        ch = default

    print()
    return ch


def get_extensions_from_files(files) -> list:
    exts = set()
    for file_name in files:
        m = re.match(r'.*\bsource/extensions/(omni\.[^/]+)/', file_name)
        if m:
            exts.add(m.group(1))
    return list(sorted(exts))


def get_changed_files(reference_branch, path=None):
    command = ['git', 'diff', '--name-only', reference_branch]
    if path is not None:
        command.append(path)
    return exec_command(command)


def get_user_name():
    return exec_command(['git', 'config', '--get', 'user.name'])[0]


def get_likely_reference_branch():
    output = exec_command(['git', 'log', '--graph', '--abbrev-commit',
                           '--pretty=format:"%h -%d %s <%an>"'])
    user_name = get_user_name()

    branches = []
    for line in output:
        print(line)
        m = re.match(r'^\* +"([\da-f]+) - +(.+)<(.+)>', line)
        if m:
            current_branch, comment, current_user_name = m.groups()
            branches.append(
                {
                    'sha': current_branch,
                    'comment': comment,
                    'user': current_user_name
                }
            )

            # Return if commit is a Merge
            if 'Merge branch' in comment:
                return branches

            # Return if commit is pushed
            if 'origin/main' in comment:
                return branches

            # Return if user changes
            if current_user_name != user_name:
                return branches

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
    for ogn_file_name in ogn_files:
        old = get_file_name_text(reference_branch, ogn_file_name)
        if len(old) == 0:
            return True
        old = json.loads(old)
        old = flatten_json(old)

        new = get_file_name_text('HEAD', ogn_file_name)
        if len(new) == 0:
            return True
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


def edit_file_name(file_name):
    process = subprocess.Popen(['emacs', file_name], stdout=PIPE, stderr=PIPE)
    process.communicate()


if __name__ == '__main__':
    main([])
