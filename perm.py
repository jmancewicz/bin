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


def tight_filter_by_letters(words, letters, singles, num_wildcards):
    candidates = []

    for word in words:
        test_word = f"{word}"
        for letter in letters:
            if letter in word:
                test_word = test_word.replace(letter, "", 1)

        test_length = len(test_word)

        single_in_test = any([letter in test_word for letter in singles])
        if single_in_test:
            test_length -= 1

        if test_length <= num_wildcards:
            candidates.append(word)
    return candidates


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("letters", type=str, nargs=1, help="list of letters")
    parser.add_argument("singles", nargs="?", default=[], help="single letters")
    parser.add_argument("--test", "-t", action="store_true", help="test")
    return parser.parse_args()


def find_matches(letters, singles, words):
    num_wildcards = letters.count(".")
    max_length = get_max_length(letters, singles)

    words = filter_words_by_length(words, max_length)

    letter_set = set(letters)
    singles_set = set(singles)
    print("letters:", letters)
    print("singles:", singles)
    print("letter_set:", letter_set)
    print("singles_set:", singles_set)

    words = filter_words_by_letter_set(words, letter_set, singles_set, num_wildcards)

    words = tight_filter_by_letters(words, letters, singles, num_wildcards)

    for word in words:
        print(f"{len(word)}" + ' ' + word)


def main():
    args = get_arguments()
    if args.test:
        letters = 'cat.'
        singles = 'd'
        words = ['cat', 'cats', 'cad', 'caddy']
        find_matches(letters, singles, words)
        return

    letters = args.letters[0]
    singles = args.singles if args.singles else ""
    words = read_words(WORD_FILE)
    find_matches(letters, singles, words)


if __name__ == "__main__":
    main()
