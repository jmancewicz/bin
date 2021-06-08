#!/usr/bin/env python3
import os
import re
import subprocess

import toml
from termcolor import colored


def get_extension(extension):
    extensions = get_extensions([extension])
    if len(extensions) == 1:
        return extensions[0]
    if len(extensions) == 0:
        print(colored(f'No extension found for {extension}', 'red'))
    elif len(extensions) > 1:
        print(colored(f'Multiple matches for {extension}', 'red'))
    return None


def get_extensions(extensions):
    dirs = get_changed_extensions()
    output = set()
    for extension in extensions:
        print(extension)
        for directory in dirs:
            output = output.union(re.findall(fr'(.*\.\w*{extension}\w*)', directory))
    return list(output)


def get_changed_extensions():
    extension_pfx = 'omni.'
    dirname = 'source/extensions'
    dirs = os.listdir(dirname)
    dirs = [d for d in dirs if d.startswith(extension_pfx)]

    process = subprocess.Popen(['git', 'diff', '--name-only', 'origin/main'], cwd=dirname,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    stdout, stderr = process.communicate()
    output = stdout.decode('utf-8').strip('\n').split('\n')

    dirs = sorted(set([name.split('/')[2] for name in output]))

    return dirs


def get_all_extensions():
    extension_pfx = 'omni.'
    dirs = os.listdir('source/extensions')
    dirs = [d for d in dirs if d.startswith(extension_pfx)]
    return dirs


def get_changelog_file(extension):
    extension_file = get_extension_file(extension)
    with open(extension_file) as fp:
        data = toml.load(fp)
        if 'changelog' not in data['package'].keys():
            print(data['package'].keys())
            print(f'Changelog not in {extension_file}')
            return None
        file = f'source/extensions/{extension}/{data["package"]["changelog"]}'
        return file


def get_extension_file(extension):
    file = f'source/extensions/{extension}/config/extension.toml'
    return file
