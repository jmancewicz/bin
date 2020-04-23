#!/usr/bin/env python3

import os

build_obj_dir = 'objDebug/u-Ubuntu-16.04-x86_64-gcc482'


def remove_prefix(text, prefix):
    if text.startswith(prefix):
        return text[len(prefix):]
    return text  # or whatever


def get_file_with_extension(root_dir, extension):
    output = []
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(extension):
                output.append(os.path.join(root, file))
    return output


def get_files_from_depend_file(depend_file_name):
    output = []
    with open(depend_file_name) as fp:
        for line in fp.readlines():
            line = line.strip('\n\t\r: \\')
            line = line.split(' ')
            output += line
    if len(output) > 0:
        output[0] = output[0].strip(':')
        output[0] = output[0].replace('$(BUILD_OBJ_DIR)', build_obj_dir)
    return output


mtimes = dict()


def get_mtime(filename):
    if filename in mtimes.keys():
        return mtimes[filename]
    mtime = os.path.getmtime(filename) if os.path.exists(filename) else None
    mtimes[filename] = mtime
    return mtime


file_number = 0


def check_times(files):
    global file_number
    o_filename = files[0]
    o_mtime = get_mtime(o_filename)
    if o_mtime is None:
        print(f'Build nonexistent file {o_filename}')
        print(files)

    newer = set()
    for filename in files[1:]:
        mtime = get_mtime(filename)
        if mtime is not None and mtime > o_mtime:
            newer.add(filename)

    if len(newer) > 0:
        file_number += 1
        print(f'{file_number} Build {o_filename} because of {" ".join(newer)}')


depend_files = get_file_with_extension('./.depend/u-Ubuntu-16.04-x86_64-gcc482/', '.d')

for depend_file in depend_files:
    source_files = get_files_from_depend_file(depend_file)
    check_times(source_files)

print(f'Checked {len(mtimes.keys())} files.')
