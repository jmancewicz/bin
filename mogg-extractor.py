#!/usr/bin/env python3
import argparse
import struct
import subprocess
import os


def extract_mogg_tracks(mogg_path, output_dir, output_format):
    os.makedirs(output_dir, exist_ok=True)

    # Probe the number of audio channels using ffprobe
    cmd_probe = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=channels", "-of", "default=noprint_wrappers=1:nokey=1",
        mogg_path
    ]
    num_channels = int(subprocess.check_output(cmd_probe).decode().strip())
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


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("mogg_path", type=str, nargs='+',)
    # parser.add_argument("output_dir", type=str)
    parser.add_argument("--output_format", "-f", type=str, choices=["ogg", "mp3", "wav"], default="ogg")
    return parser.parse_args()


def main():
    args = get_args()
    for mogg_path in args.mogg_path:
        if not mogg_path.endswith(".mogg"):
            continue
        output_dir = os.path.splitext(os.path.basename(mogg_path))[0]
        output_format = args.output_format
        print(f"Extracting mogg tracks from {mogg_path}")
        extract_mogg_tracks(mogg_path, output_dir, output_format)


if __name__ == "__main__":
    main()

# Example usage:
# extract_mogg_tracks("song.mogg")
