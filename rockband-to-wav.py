#!/usr/bin/python3

import argparse
import os
import re
import subprocess


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Convert Rock Band files to WAV files')
    parser.add_argument('input', help='Input dir')
    parser.add_argument('output', help='Output file')
    parser.add_argument('-d', '--drumless', action='store_true', help='Remove drums from the audio')
    return parser.parse_args()


def get_input_files(input_dir) -> list[str]:
    inputs: list[str] = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.endswith('.ogg'):
                inputs.append(os.path.join(root, file))
    return inputs


def filter_drumless(inputs: list[str]) -> list[str]:
    drum_words = ['drum', 'cymbals']
    drumless = []
    for input_item in inputs:
        file_name = os.path.basename(input_item)
        if any(word in file_name.lower() for word in drum_words):
            print(f'Skipping {file_name} as it contains drums')
            continue
        drumless.append(input_item)
    return drumless


def main():
    args = get_args()
    for input_dir in os.listdir(args.input):
        print(input_dir)

        inputs = get_input_files(input_dir)
        if args.drumless:
            print('Removing drums from audio')
            inputs = filter_drumless(inputs)

        print('\n'.join(inputs))

        directory = os.path.basename(input_dir).rstrip('/')
        output = f"{directory}.wav"

        cmd = f"/opt/homebrew/bin/ffmpeg -y"
        # cmd += " -acodec libvorbis"
        for input_file in inputs:
            cmd += f" -i '{input_file}'"
        cmd += f" -filter_complex amix=inputs={len(inputs)}:duration=longest"
        # cmd += " -acodec pcm_s16le"
        cmd += "  -ar 44100"
        cmd += f" '{args.output}/{output}'"

        print(cmd)
        subprocess.run(cmd, shell=True)


if __name__ == '__main__':
    # main()
    for input_file in os.listdir("/Volumes/TD-50X"):
        print(input_file)

        # Green Day
        # source = f"/Volumes/TD-50X/{input_file}"
        # target = f"/Volumes/TD-50X/{input_file.replace('Green Day - ', 'GD ')}"
        # if source != target:
        #     print(f"Renaming {source} to {target}")
        #     os.rename(source, target)

        m = re.match(r"[\d-]+ (.+)", input_file)
        if m:
            source = f"/Volumes/TD-50X/{input_file}"
            target_file = m.group(1)
            target_file = target_file.replace(" Line 1 ", " Line ")
            target_file = target_file.replace(" Line 2 ", " Line ")
            target_file = target_file.replace(" Without Drums ", " ")
            target_file = target_file.replace(" Session ", " ")
            target_file = f"RM {target_file}"
            target = f"/Volumes/TD-50X/{target_file}"
            if source != target:
                print(f"Renaming {source} to {target}")
                os.rename(source, target)
