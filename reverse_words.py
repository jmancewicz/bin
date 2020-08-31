#!/usr/bin/env python3


def main():
    words_file = 'enable1.txt'
    word_set, words = load_words(words_file)
    print_reverse_matches(word_set, words)


def load_words(words_file):
    word_set = set()
    words = []
    with open(words_file) as fp:
        for line in fp.readlines():
            line = line.strip('\n')
            words.append(line)
            word_set.add(line)
    return word_set, words


def print_reverse_matches(word_set, words):
    for word in words:
        reverse_word = word[::-1]
        if reverse_word in word_set:
            print(word, reverse_word)

main()
