#!/usr/bin/python

import argparse
from collections import defaultdict

WORD_FILE = "/Users/joe/enable1.txt"


def read_words(filename):
    with open(filename) as f:
        return f.read().split()


def get_max_length(letters, singles):
    max_length = len(letters)
    if singles:
        max_length += 1
    return max_length


def filter_words_by_length(words, max_length):
    filtered_words = []
    for word in words:
        if len(word) <= max_length:
            filtered_words.append(word)
    return filtered_words


def filter_words_by_letter_set(words, letter_set, singles_set, num_wildcards):
    candidates = []
    for word in words:
        word_set = set(word)
        diff_set = word_set - letter_set
        diff_set = diff_set - singles_set

        if len(diff_set) <= num_wildcards:
            candidates.append(word)
    return candidates


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("letters", type=str, nargs=1, help="list of letters")
    parser.add_argument("singles", nargs="?", default=[], help="single letters")
    return parser.parse_args()


def main():
    args = get_arguments()
    letters = args.letters[0]
    singles = args.singles if args.singles else ""

    num_wildcards = letters.count(".")
    max_length = get_max_length(letters, singles)

    words = read_words(WORD_FILE)
    words = filter_words_by_length(words, max_length)

    letter_set = set(letters)
    singles_set = set(singles)
    print("letters:", letters)
    print("singles:", singles)
    print("letter_set:", letter_set)
    print("singles_set:", singles_set)

    words = filter_words_by_letter_set(words, letter_set, singles_set, num_wildcards)

    for word in words:
        print(f"{len(word)}" + ' ' + word)


if __name__ == "__main__":
    main()
