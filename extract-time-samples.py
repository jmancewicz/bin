#!/usr/bin/env python

import re
import sys


class FrameRange:
    def __init__(self, start, end):
        self.start = start
        self.end = end

    def __str__(self):
        return f"{self.start} - {self.end} ({self.end - self.start + 1})"

    def intersects(self, other):
        return (other.start <= self.start <= other.end) \
            or (other.start <= self.end <= other.end) \
            or (self.start <= other.start <= self.end) \
            or (self.start <= other.end <= self.end)

    def expand(self, other):
        self.start = min(self.start, other.start)
        self.end = max(self.end, other.end)


class Primitive:
    def __init__(self, indent, primitive_type, name):
        self.indent = indent
        self.primitive_type = primitive_type
        self.name = name


def parse_usda_file(file_path, frange_list):
    stack = []
    with open(file_path) as fp:
        lines = fp.readlines()

        for line in lines:
            if len(stack) > 0 and line.startswith(stack[-1].indent + '}'):
                stack.pop()
                print("stack:", len(stack))

            m = re.match(r'.*timeSamples', line)
            if m:
                print("timeSamples:", len(stack), [p.primitive_type for p in stack])

            m = re.match(r'^(\s*)def\s+(\w+)\s+"(.+)"', line)
            if m:
                indent = m.group(1)
                primitive_type = m.group(2)
                name = m.group(3)
                stack.append(Primitive(indent, primitive_type, name))
                print(f"{indent}{primitive_type} {name}")


def split_time_samples(file_path):
    with open(file_path) as fp:
        lines = fp.readlines()

        time_samples = []
        in_time_samples = False
        prev_sample_time = -99999999
        fs = 0
        fe = 0
        franges = set()
        for line in lines:
            m = re.match(r'^.*\.timeSamples = .*', line)
            if m:
                in_time_samples = True

            if in_time_samples:
                time_samples.append(line)

                m = re.match(r'^\s*(\d+):.*$', line)
                if m:
                    sample_time = int(m.group(1))
                    if sample_time != prev_sample_time + 1:
                        franges.add(f"{fs} - {fe}")
                        fs = sample_time
                        fe = sample_time
                    else:
                        fe = sample_time

                    prev_sample_time = sample_time

            if in_time_samples:
                m = re.match(r'^.*}\n$', line)
                if m:
                    in_time_samples = False
        franges.add(f"{fs} - {fe}")

        frange_list = []
        for frange_str in sorted(list(franges)):
            fs, fe = frange_str.split(' - ')
            fs = int(fs)
            fe = int(fe)

            frange = FrameRange(fs, fe)
            added = False
            for frange2 in frange_list:
                if frange2.intersects(frange):
                    frange2.expand(frange)
                    added = True
                    break
            if not added:
                frange_list.append(frange)

    print(f"Found {len(frange_list)} frame ranges:")
    for i, frange in enumerate(frange_list):
        print(i, frange)
    return frange_list

def main():
    frange_list = split_time_samples(sys.argv[1])
    parse_usda_file(sys.argv[1], frange_list)


if __name__ == '__main__':
    main()
