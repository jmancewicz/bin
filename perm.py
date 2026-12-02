#!/usr/bin/python

import argparse
from collections import defaultdict

WORD_FILE = "/Users/joe/enable1.txt"


def read_words(filename):
    with open(filename) as f:
        return f.read().split()


def build_word_map(words):
    word_map = defaultdict(list)
    for word in words:
        sorted_word = "".join(sorted(word))
        word_map[sorted_word].append(word)
    return word_map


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

def get_candidates(word_map, letter_set, singles):
    candidates = []
    for word in word_map.keys():
        word_set = set(word)
        diff = word_set - letter_set
        if diff:
            continue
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
    singles = args.singles[0] if args.singles else ""

    letter_set = set(letters)
    max_length = get_max_length(letters, singles)

    words = read_words(WORD_FILE)
    words = filter_words_by_length(words, max_length)
    word_map = build_word_map(words)

    candidates = get_candidates(word_map, letter_set, singles)
    for word in candidates:
        print(f"{len(word)}" + ' ' + word, word_map[word])


if __name__ == "__main__":
    main()
