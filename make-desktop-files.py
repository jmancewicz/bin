#!/usr/bin/env python3
import glob
import os
import re
import subprocess


def get_text(kit_path):
    name, target = get_repo_and_app_names(kit_path)
    version = get_version(kit_path)

    real_kit_path = get_real_kit_path(kit_path)
    kit_dir = os.path.realpath(kit_path)
    icon_path = get_icon_path(kit_path)
    title = get_title(kit_path)

    return \
        f"""
[Desktop Entry]
Name=Kit ({name} {target})
Keywords=font;unicode;
Exec={real_kit_path}
Icon={icon_path}
Terminal=true
Type=Application
Categories=Development;Graphics;
StartupNotify=true

StartupWMClass={title} {version}
"""


def get_icon_path(kit_path):

    path = re.sub(r'/source/apps/.*',
                  r'/_build/linux-x86_64/release/kit/resources/desktop-icons/omniverse_256.png',
                  kit_path)
    print(kit_path)
    print(path)
    return path


def get_real_kit_path(kit_path):
    return os.path.join(os.path.realpath(kit_path), 'kit')


def get_desktop_file_path(kit_path):
    name, target = get_repo_and_app_names(kit_path)
    file_path = f'/home/jmancewicz/.local/share/applications/omniverse-kit-{name}-{target}.desktop'
    return file_path


def get_repo_and_app_names(kit_path):
    m = re.match(r'/work/dev/([^/]+)/source/apps/([^/]+)\.kit', kit_path)
    assert m
    return m.group(1), m.group(2)


def get_title(kit_path: str):
    title = get_title_for_path(kit_path)
    if title is None:
        real_kit_path = get_real_kit_path(kit_path)
        title = get_title_for_path(real_kit_path)
    if title is None:
        raise FileNotFoundError(f'Title not found for {kit_path}')
    return title


def get_title_for_path(kit_path: str):
    path = re.sub(r'/source/apps/.*', r'/source/apps/', kit_path)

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
                title = title.strip('"')
                return title

    return None


def get_version(app_path):
    app_path = os.path.realpath(app_path)

    version_path = re.sub(r'source/apps/.*',
                          r'_build/linux-x86_64/release/kit/plugins/libomni.kit.app.plugin.so',
                          app_path)

    if not os.path.exists(version_path):
        raise FileNotFoundError(f'File not found: {version_path}')

    # output = subprocess.check_output([f'strings {version_path} | grep -F +release'], shell=True)
    output = subprocess.check_output(['strings', version_path]).decode().split('\n')

    for line in output:
        m = re.match(r'\d.*(\+release|\.local).*', line)
        if m:
            return line
    raise FileNotFoundError(f'Version not found: {version_path}')


def make_app_files():
    app_paths = glob.glob('/work/dev/*/source/apps/*.kit')

    app_paths = list(filter(lambda x: '.next.' not in x, app_paths))
    app_paths = list(filter(lambda x: '.test_ext' not in x, app_paths))

    for app_path in app_paths:
        file_path = get_desktop_file_path(app_path)
        try:
            text = get_text(app_path)
            print(f'Writing {file_path}')
            with open(file_path, 'w') as fp:
                fp.write(text)
        except FileNotFoundError as e:
            pass
            # print(e)
        except subprocess.CalledProcessError as e:
            pass
            # print(e)


def main():
    make_app_files()
    os.system('update-desktop-database ~/.local/share/applications')


main()
