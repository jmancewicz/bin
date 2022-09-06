#!/usr/bin/env python3
import os
import re
import sys
import subprocess


def main():
    args = sys.argv[1:]
    if len(args) > 0:
        print(len(sys.argv))
        branch = "HEAD"
        if not os.path.exists(args[0]):
            branch = args[0]
            args = args[1:]
        print(f"branch {branch}")
        print(args)

        for arg in args:
            base = os.path.basename(arg)
            print(base)
            tempfile = subprocess.run(["mktemp", f"/tmp/clion.XXXXXXXXX.{base}"],
                                      stdout=subprocess.PIPE).stdout.decode("utf-8").split("\n")[0]

            subprocess.run(f"git show {branch}:{arg} > {tempfile}", shell=True)
            os.system(f"clion diff {tempfile} {arg}")


if __name__ == "__main__":
    main()
