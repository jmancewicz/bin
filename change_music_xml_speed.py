#!/usr/bin/env python3
import argparse
import re

types = [
    'whole',
    'half',
    'quarter',
    'eighth',
    '16th',
    '32nd',
    '64th',
    '128th',
    '256th',
]


def change_type(line, change):
    m = re.search(r'<type>(.+)</type>', line)
    if m:
        current = m.group(1)
        assert(current in types, f"'{current}' is not a valid type")
        idx = types.index(current)
        if change == 'up':
            idx = idx + 1
            assert(idx < (len(types)) - 1)
        else:
            assert(idx > 0)
            idx = idx - 1
        newer = types[idx]

        # print(current, newer, end='')
        line = line.replace(current, newer)
    return line

def change_measure(line, change):
    m = re.search(r'<measure number="(.+)">', line)
    if m:
        current = int(m.group(1))
        if change == 'up':
            if current % 2 == 0:
                # Remove line
                line = ''
            else:
                newer = (current - 1)//2 + 1
                line = line.replace(str(current), str(newer))
    return line

def change_tempo(line, change):
    m = re.search(r'<sound tempo="(\d+)"/>', line)
    if m:
        current = int(m.group(1))
        if change == 'up':
                newer = current//2
                print(current, newer, line, end='')
                line = line.replace(str(current), str(newer))
                print(current, newer, line, end='')

    m = re.search(r'<per-minute>(\d+)</per-minute>', line)
    if m:
        current = int(m.group(1))
        if change == 'up':
                newer = current//2
                print(current, newer, line, end='')
                line = line.replace(str(current), str(newer))
                print(current, newer, line, end='')
    return line

def change_music_xml_speed(text, change):
    assert change == "up", "Change must be 'up' for now"
    new_text = []
    if change == "up":
        new_text = []
        for line in text:
            line = change_type(line, change)
            line = change_measure(line, change)

            if "tempo" in line or "per-minute" in line:
                print(line, end='')
            line = change_tempo(line, change)
            if "tempo" in line or "per-minute" in line:
                print(line, end='')
            if line == '':
                new_text[-1] = line
            else:
                new_text.append(line)
            # new_text.append(line)
    return new_text


def read_xml(file_path):
    with open(file_path, 'r') as f:
        content = f.readlines()
        return content

def write_xml(file_path, content):
    with open(file_path, 'w') as f:
        f.writelines(content)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', help='source xml file')
    parser.add_argument('destination', help='destination xml file')
    parser.add_argument('--dry-run', action='store_true', help='dry run')
    parser.add_argument('--change', type=str, default='up', choices=['up', 'down', 'none'], help='change')
    parser.add_argument('-v', '--verbose', required=False, help='verbose mode', default=False, action='store_true')
    return parser.parse_args()

def main():
    args = get_args()
    text = read_xml(args.source)
    text = change_music_xml_speed(text, args.change)
    write_xml(args.destination, text)

if __name__ == '__main__':
    main()
