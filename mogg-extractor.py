#!/usr/bin/env python3
import argparse
import json
import subprocess
import os
from typing import Any


def generate_sidecar_file(mogg_path, sidecar_path):
    data = generate_sidecar_data(mogg_path)

    print(f"Writing sidecar to {sidecar_path}")
    with open(sidecar_path, "w") as f:
        json.dump(data, f, indent=2)
        print(json.dumps(data, indent=2))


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
    return data


def extract_mogg_tracks(mogg_path, output_dir, output_format):
    os.makedirs(output_dir, exist_ok=True)

    num_channels = get_num_channels(mogg_path)
    print(f"Found {num_channels} channels. Extracting...")

    # Use ffmpeg's channelsplit filter to write each channel to its own file
    base_name = os.path.splitext(os.path.basename(mogg_path))[0]
    for ch in range(num_channels):
        out_file = os.path.join(output_dir, f"track_{ch:02d}.{output_format}")
        cmd_split = [
            "ffmpeg", "-y", "-v", "error", "-i", mogg_path,
            "-af", f"pan=mono|c0=c{ch}",
            out_file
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
    num_channels = int(subprocess.check_output(cmd_probe).decode().strip())
    return num_channels


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("mogg_path", type=str, nargs='+', )
    # parser.add_argument("output_dir", type=str)
    parser.add_argument("--output_format", "-f", type=str, choices=["ogg", "mp3", "wav"], default="ogg")
    parser.add_argument("--generate-sidecar", "-g", action="store_true")
    return parser.parse_args()


def main():
    args = get_args()
    for mogg_path in args.mogg_path:
        if not mogg_path.endswith(".mogg"):
            continue
        if args.generate_sidecar:
            sidecar_path = mogg_path.replace(".mogg", ".sidecar")
            generate_sidecar_file(mogg_path, sidecar_path)
        else:
            output_dir = os.path.splitext(os.path.basename(mogg_path))[0]
            output_format = args.output_format
            print(f"Extracting mogg tracks from {mogg_path}")
            extract_mogg_tracks(mogg_path, output_dir, output_format)


if __name__ == "__main__":
    main()

# Example usage:
# extract_mogg_tracks("song.mogg")
