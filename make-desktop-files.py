#!/usr/bin/env python3
import glob
import os
import re


def get_text(kit_path):
    name, target = get_name_and_target(kit_path)
    version = get_version(kit_path)

    real_kit_path = get_real_kit_path(kit_path)
    kit_dir = os.path.realpath(kit_path)
    title = get_title(kit_path)

    return \
        f"""
[Desktop Entry]
Name=Kit ({name} {target})
Keywords=font;unicode;
Exec={real_kit_path}
Icon={kit_dir}/resources/desktop-icons/omniverse_256.png
Terminal=true
Type=Application
Categories=Development;Graphics;
StartupNotify=true

StartupWMClass={title} {version}+.0.00Dev000.gitlab
"""


def get_real_kit_path(kit_path):
    return os.path.join(os.path.realpath(kit_path), 'kit')


def get_file_path(kit_path):
    name, target = get_name_and_target(kit_path)
    file_path = f'/home/jmancewicz/.local/share/applications/omniverse-kit-{name}-{target}.desktop'
    return file_path


def get_name_and_target(kit_path):
    m = re.match(r'/work/dev/([^/]+)/(kit/|)_build/linux-x86_64/(\w+)/kit', kit_path)
    assert m
    return m.group(1), m.group(3)


def get_title(kit_path: str):
    title = get_title_for_path(kit_path)
    if title is None:
        real_kit_path = get_real_kit_path(kit_path)
        title = get_title_for_path(real_kit_path)
    assert title is not None
    return title


def get_title_for_path(kit_path: str):
    path = re.sub(r'/_build/.*', r'/source/apps/', kit_path)

    end = 'omni.app.full.kit' if '/kit/source/' in path else '*.kit'
    path = os.path.join(path, end)

    paths = glob.glob(path)

    paths = list(filter(lambda x: '.next.' not in x, paths))
    paths = list(filter(lambda x: '.test_ext' not in x, paths))

    if len(paths) != 1:
        print(f'Change list filters for {kit_path}')
        print(paths)
    assert len(paths) == 1

    with open(paths[0]) as fp:
        for line in fp:
            m = re.match(r'title\s*=\s*(.*)', line)
            if m:
                title = m.group(1)
                return title

    return None


def get_version(kit_path):
    path = os.path.realpath(kit_path)
    version_file = 'VERSION'
    while not os.path.exists(os.path.join(path, version_file)):
        path = os.path.dirname(path)

    assert path != ''
    version_path = os.path.join(path, version_file)
    with open(version_path) as fp:
        version = fp.readline()
        version = version.strip('\n')
    return version


def main():
    kit_paths = glob.glob('/work/dev/*/kit/_build/linux-x86_64/*/kit') + \
                glob.glob('/work/dev/*/kit/_build/linux-x86_64/*/kit')

    for kit_path in kit_paths:
        file_path = get_file_path(kit_path)
        text = get_text(kit_path)
        print(f'Writing {file_path}')
        with open(file_path, 'w') as fp:
            fp.write(text)

    os.system('update-desktop-database ~/.local/share/applications')


main()
