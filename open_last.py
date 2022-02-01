#!/usr/bin/env python3

import os
import sys

"""
Open the last saved usda file
"""
try:
    import omni.usd

    has_usd = True
except:
    has_usd = False
import subprocess


def open_last(partial_name):
    """
    Open the last saved usda file
    :return:
    """

    root = "/home/jmancewicz/dev/particle-system"
    root = os.getcwd()
    # path = f"{root}/source/extensions/omni.*/data/usd/*.usda {root}/*.usda {root}/*.usd {root}/*/*.usd {root}/*/*.usda /home/jmancewicz/dev/usd/*/*.usda /home/jmancewicz/dev/usd/*/*.usd"
    path = f"{root}/source/extensions"
    file = get_last_saved_file(path, partial_name)

    print(file)

    if has_usd:
        omni.usd.get_context().open_stage(file)


def get_last_saved_file(path, partial_name):
    """
    Return the last saved usda file in path
    :param path: search path
    :return: last saved file
    """

    # args = f"ls -1t {path}"
    args = fr"find {path} -name {partial_name}\*.usda | xargs ls -1t"

    process = subprocess.Popen(args, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = process.communicate()
    file = out.decode().split("\n")[0]
    return file


part = sys.argv[1] if len(sys.argv) > 1 else ''

open_last(part)
