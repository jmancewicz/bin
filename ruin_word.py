#!/usr/bin/env python3

import sys

# load words
words_file = 'enable1.txt'

words = []
with open(words_file) as fp:
    for line in fp.readlines():
        line = line.strip('\n')
        # print(line)
        words.append(line)

orig = " ".join(sys.argv[1:])
args = sys.argv[1:]
for w, arg in enumerate(args):
    caps = arg == arg.capitalize()
    arg = arg.lower()
    l = len(arg)
    for word in words:
        ll = len(word)

        # Same length as the arg word
        if ll == l and word != arg:
            for i in range(ll):
                if word[:i] == arg[:i] and word[i + 1:] == arg[i + 1:]:
                    # print(f'{arg} => {word}')
                    if caps:
                        word = word.capitalize()
                    new_args = args[:w] + [word] + args[w+1:]
                    print(f'{" ".join(new_args)}')

        # if we remove a letter from the arg
        if ll == l - 1:
            for i in range(l):
                # print(i, arg, arg[:i], word[i + 1:], arg[:i] + arg[i + 1:])
                if arg[:i] + arg[i + 1:] == word:
#                    print(f'{arg} => {word}')
                    if caps:
                        word = word.capitalize()
                    new_args = args[:w] + [word] + args[w+1:]
                    print(f'{" ".join(new_args)}')

        # if we remove a letter from the word (add a letter to the arg
        if ll == l + 1:
            for i in range(l):
                # print(i, arg, arg[:i], word[i + 1:], arg[:i] + arg[i + 1:])
                if word[:i] + word[i + 1:] == arg:
#                    print(f'{arg} => {word}')
                    if caps:
                        word = word.capitalize()
                    new_args = args[:w] + [word] + args[w+1:]
                    print(f'{" ".join(new_args)}')
