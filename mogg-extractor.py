#!/usr/bin/env python3
import argparse
import json
import struct
import subprocess
import os
from typing import Any


def make_temp_mogg_files(mogg_path, output_dir) -> str:
    os.makedirs(output_dir, exist_ok=True)
    with open(mogg_path, "rb") as f:
        # Read the first 8 bytes: version (4 bytes) and Ogg start offset (4 bytes)
        header = f.read(8)
        version, ogg_offset = struct.unpack("<II", header)

        if version != 10:  # 0x0A indicates unencrypted
            raise ValueError(f"Unsupported or encrypted MOGG version: {version}")

        # Jump directly to the start of the standard Ogg stream and read the rest
        f.seek(ogg_offset)
        ogg_data = f.read()

    # Save the stripped single multi-channel Ogg temporarily
    temp_ogg = os.path.join(output_dir, "temp_multichannel.ogg")
    with open(temp_ogg, "wb") as f:
        f.write(ogg_data)
    return temp_ogg


def generate_sidecar_file(mogg_path, sidecar_path):
    data = generate_sidecar_data(mogg_path)

    print(f"Writing sidecar to {sidecar_path}")
    with open(sidecar_path, "w") as f:
        json.dump(data, f, indent=2)


def generate_sidecar_data(mogg_path) -> dict[Any, Any]:
    num_channels = get_num_channels(mogg_path)
    print(f"Found {num_channels} channels.")

    channel_map = {
        "drums": 8,
        "bass": 2,
        "guitar": 2,
        "vocals": 2
    }

    data = {}
    n = 0
    for name, channels in channel_map.items():
        data[name] = list(range(n, n + channels))
        n += channels

    if n < num_channels:
        data["extra"] = list(range(n, num_channels))

    print(json.dumps(data, indent=2))
    return data


def list_channels(mogg_path) -> None:
    num_channels = get_num_channels(mogg_path)
    print(f"Found {num_channels} channels.")


def make_pan_argument(channels):
    """pan=stereo|c0=0.25*c0+0.25*c2+0.25*c3+0.25*c4|c1=0.25*c1+0.25*c3+0.25*c5+0.25*c7" output.wav"""

    def compose_channels(side):
        return "+".join([f"c{c}" for c in side])

    if len(channels) == 1:
        pan = f"pan=mono|c0=c{channels[0]}"
    else:
        # interleaved
        left = compose_channels(channels[0::2])
        right = compose_channels(channels[1::2])
        pan = f"pan=stereo|c0={left}|c1={right}"
    return pan


def extract_mogg_tracks_from_sidecar(mogg_path, output_dir, output_format):
    os.makedirs(output_dir, exist_ok=True)
    data = generate_sidecar_data(mogg_path)
    for name, channels in data.items():
        out_file = os.path.join(output_dir, f"{name}.{output_format}")
        pan = make_pan_argument(channels)
        cmd_split = [
            "ffmpeg", "-y", "-v", "error", "-i", mogg_path, "-af", pan, out_file
        ]
        subprocess.run(cmd_split, check=True)
        print(f"Saved: {out_file}")


def extract_mogg_all_tracks(mogg_path, output_dir, output_format):
    os.makedirs(output_dir, exist_ok=True)

    num_channels = get_num_channels(mogg_path)
    print(f"Found {num_channels} channels. Extracting...")

    # Use ffmpeg's channelsplit filter to write each channel to its own file
    base_name = os.path.splitext(os.path.basename(mogg_path))[0]
    for ch in range(num_channels):
        out_file = os.path.join(output_dir, f"track_{ch:02d}.{output_format}")
        cmd_split = [
            "ffmpeg", "-y", "-v", "error", "-i", mogg_path, "-af", f"pan=mono|c0=c{ch}", out_file
        ]
        subprocess.run(cmd_split, check=True)
        print(f"Saved: {out_file}")


def get_num_channels(mogg_path) -> int:
    # Probe the number of audio channels using ffprobe
    cmd_probe = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=channels", "-of", "default=noprint_wrappers=1:nokey=1",
        mogg_path
    ]
    try:
        num_channels = int(subprocess.check_output(cmd_probe).decode().strip())
        return num_channels
    except subprocess.CalledProcessError as e:
        print(e.output)
        print(" ".join(cmd_probe))


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("mogg_path", type=str, nargs='+', )
    # parser.add_argument("output_dir", type=str)
    parser.add_argument("--output_format", "-f", type=str, choices=["ogg", "mp3", "wav"], default="ogg")
    parser.add_argument("--generate-sidecar", "-g", action="store_true")
    parser.add_argument("--list-channels", "-l", action="store_true")
    parser.add_argument("--sidecar", "-s", action="store_true")
    return parser.parse_args()


def main():
    args = get_args()
    for mogg_path in args.mogg_path:
        if not mogg_path.endswith(".mogg"):
            continue
        output_dir = os.path.splitext(mogg_path)[0]
        output_format = args.output_format

        mogg_path = make_temp_mogg_files(mogg_path, output_dir)
        if args.list_channels:
            list_channels(mogg_path)
        elif args.generate_sidecar:
            sidecar_path = mogg_path.replace(".mogg", ".sidecar")
            generate_sidecar_file(mogg_path, sidecar_path)
        elif args.sidecar:
            print(f"Extracting mogg tracks from {mogg_path}")
            extract_mogg_tracks_from_sidecar(mogg_path, output_dir, output_format)
        else:
            print(f"Extracting mogg tracks from {mogg_path}")
            extract_mogg_all_tracks(mogg_path, output_dir, output_format)


if __name__ == "__main__":
    main()

# Example usage:
# extract_mogg_tracks("song.mogg")
