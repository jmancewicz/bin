#!/usr/bin/python3

import argparse
import re
from dataclasses import dataclass

WORD_FILE = "/Users/joe/enable1.txt"

RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
BOLD = "\033[1m"
RESET = "\033[0m"


@dataclass
class Word(object):
    word: str
    score: int

    def __str__(self):
        return f'{self.score} {len(self.word)} {self.word}'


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


def filter_words_by_exact_length(words, length):
    if length > 0:
        filtered_words = [word for word in words if len(word) == length]
        return filtered_words
    return words


def filter_words_by_letter_set(words, letter_set, singles_set, num_wildcards):
    candidates = []
    for word in words:
        word_set = set(word)
        diff_set = word_set - letter_set
        diff_set = diff_set - singles_set

        if len(diff_set) <= num_wildcards:
            candidates.append(word)
    return candidates


def score_letter(letter):
    # • 0    points: Blank(3    tiles)
    # • 1    point: A(9), E(12), I(8), N(5), O(8), R(6), S(5), T(6)
    # • 2    points: D(4), L(4), U(3)
    # • 3    points: C(2), H(3), M(2), P(2)
    # • 4    points: B(2), F(2), G(3), Y(2)
    # • 5    points: W(2)
    # • 6    points: K(1), V(2)
    # • 8    points: X(1)
    # • 10   points: J(1), Q(1), Z(1)
    points = {
        'a': 1,
        'b': 4,
        'c': 3,
        'd': 2,
        'e': 1,
        'f': 4,
        'g': 4,
        'h': 3,
        'i': 1,
        'j': 10,
        'k': 6,
        'l': 2,
        'm': 4,
        'n': 1,
        'o': 1,
        'p': 4,
        'q': 10,
        'r': 1,
        's': 1,
        't': 1,
        'u': 2,
        'v': 6,
        'w': 5,
        'x': 8,
        'y': 4,
        'z': 10
    }
    return points[letter]


def tight_filter_by_letters(words, letters, singles, num_wildcards):
    candidates = []

    for word in words:
        score = 0
        test_word = f"{word}"
        for letter in letters:
            if letter in word:
                test_word = test_word.replace(letter, "", 1)
                score += score_letter(letter)

        test_length = len(test_word)

        single_in_test = any([letter in test_word for letter in singles])
        if single_in_test:
            test_length -= 1
            single_score = max(score_letter(letter) for letter in singles if letter in test_word)
            score += single_score

        if test_length <= num_wildcards:
            candidates.append(Word(word, score))
    return candidates


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("letters", type=str, nargs=1, help="list of letters")
    parser.add_argument("singles", nargs="?", default=[], help="single letters")
    parser.add_argument("--test", "-t", action="store_true", help="test")
    parser.add_argument("--grep", "-g", type=str, help="grep")
    parser.add_argument("--existing", "-e", type=str, help="existing letters")
    parser.add_argument("--length", "-l", type=int, default=-1, help="length")
    return parser.parse_args()


def grep_words(words, grep):
    reg = re.compile(grep)
    filtered_words = []
    for word in words:
        if reg.search(word):
            filtered_words.append(word)
    return filtered_words


def highlight_word(word, grep, existing, singles):
    if existing:
        word = re.sub(fr"({existing})", fr'{GREEN}\1{RESET}', word)
    elif grep:
        word = re.sub(fr"({grep})", fr'{RED}\1{RESET}', word)
    elif singles:
        for letter in singles:
            word = re.sub(fr"({letter})", fr'{BLUE}\1{RESET}', word)
    return word


def find_matches(letters, singles, words, grep, existing, length):
    letters = f"{letters}{existing}"

    num_wildcards = letters.count(".")
    max_length = get_max_length(letters, singles)

    words = filter_words_by_length(words, max_length)
    words = filter_words_by_exact_length(words, length)

    letter_set = set(letters)
    singles_set = set(singles)

    words = filter_words_by_letter_set(words, letter_set, singles_set, num_wildcards)
    words = grep_words(words, grep)
    words = grep_words(words, existing)
    words = tight_filter_by_letters(words, letters, singles, num_wildcards)

    words = sorted(words, key=lambda w: w.score)
    for word in words:
        print(word.score, len(word.word), highlight_word(word.word, grep, existing, singles))


def main():
    args = get_arguments()
    if args.test:
        letters = 'cat.'
        singles = 'd'
        words = ['cat', 'cats', 'cad', 'caddy', 'catfood']
        existing = 'food'
        grep = ""
        length = -1
        find_matches(letters, singles, words, grep, existing, length)
        return

    letters = args.letters[0]
    singles = args.singles if args.singles else ""
    grep = args.grep if args.grep else ""
    existing = args.existing if args.existing else ""
    length = args.length
    words = read_words(WORD_FILE)
    find_matches(letters, singles, words, grep, existing, length)


if __name__ == "__main__":
    main()
