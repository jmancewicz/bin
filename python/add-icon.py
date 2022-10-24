#!/usr/bin/env python3

import subprocess

ICON_FILE = '/home/jmancewicz/.local/share/omniverse/Kit/omniverse_256.png'
#ICON_FILE = '/home/jmancewicz/.local/share/omniverse/Kit/omniverse_logo.svg'
#ICON_FILE = 'omniverse.svg'
ICON_FILE = 'omniverse_256.png'
APPS_DIR = '/home/jmancewicz/.local/share/applications'


def get_wm_class_and_pid():
    output = subprocess.run(['xprop', 'WM_CLASS', '_NET_WM_PID'],
                            stdout=subprocess.PIPE).stdout.decode('utf-8')
    output = output.split('\n')
    assert len(output) == 3

    wm_class = output[0].split('"')
    wm_class = wm_class[1]

    pid = output[1].split(' ')
    pid = pid[-1]
    return wm_class, pid


def get_command_from_pid(pid):
    output = subprocess.run(['ps', '-q', pid, '-o', 'args'],
                            stdout=subprocess.PIPE).stdout.decode('utf-8')
    output = output.split('\n')
    assert len(output) == 3
    return output[1]


def get_text(wm_class, command, icon_file):
    text = \
        f"""
    [Desktop Entry]
    Name=Kit (animation-tools animation)
    Keywords=font;unicode;
    Exec={command}
    Icon={icon_file}
    Terminal=true
    Type=Application
    Categories=Development;Graphics;
    StartupNotify=true
    StartupWMClass="{wm_class}"
    """
    return text


def get_file_name(wm_class: str):
    file_name = wm_class.replace(' | ', '-').replace(' ', '-')
    return f'{APPS_DIR}/{file_name}.desktop'


def restart_gui():
    subprocess.run([
        'busctl', '--user', 'call', 'org.gnome.Shell', '/org/gnome/Shell', 'org.gnome.Shell',
        'Eval', 's', 'Meta.restart("Restarting…")'
    ])


def main():
    wm_class, pid = get_wm_class_and_pid()
    # wm_class = "Animation Tools | Kit 104.0+master.82202.2af9c3c7.tc"
    # pid = '756035'
    command = get_command_from_pid(pid)

    if 'kit/kit' not in command:
        print(f'{command} does not look like a kit command')
        return

    file_name = get_file_name(wm_class)

    text = get_text(wm_class, command, ICON_FILE)

    print(file_name)
    print(''.join(text))
    with open(file_name, 'w') as fp:
        fp.write(text)

    restart_gui()


if __name__ == '__main__':
    main()
