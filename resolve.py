#!/usr/bin/env python
# grep_some_condition.py
import fileinput

skip = False
# Choose the first section
for line in fileinput.input(inplace=True, backup='.bak'):
    if line.startswith('<<<<<<< '):
        continue

    if line == '=======\n':
        skip = True

    if not skip:
        print line, # this goes to the current file

    if line.startswith('>>>>>>> '):
        skip = False
