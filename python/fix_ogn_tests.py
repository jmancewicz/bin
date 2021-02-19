#!/usr/bin/env python3

import json
import sys
import re


def fix_tests(file_name):
    json_file = read_json(file_name)
    for key in json_file.keys():
        print(f'Update {file_name}')
        fix_test(json_file[key], key)
    text = json.dumps(json_file, indent=2, separators=(", ", ": "), sort_keys=True)
    text = flatten_arrays(text)
    write_json(file_name, text)


def flatten_arrays(text):
    text = re.sub(r'\[\s*\[', '[[', text)
    text = re.sub(r']\s*]', ']]', text)
    text = re.sub(r'],\s*\[', '], [', text)

    text = re.sub(r'\[\s*(-?\d)', r'[\1', text)
    text = re.sub(r'(-?\d)\s*\]', r'\1]', text)
    text = re.sub(r',\s*(-?\d)', r', \1', text)

    text = re.sub(r'\s*\n', r'\n', text)

    text += '\n'
    return text


def fix_test(json_text, key):
    validate(json_text, key)

    inputs = get_inputs(json_text)
    for test in json_text['tests']:
        test_inputs = get_test_inputs(test)
        missing = inputs.difference(test_inputs)
        for item in missing:
            full_item = f'inputs:{item}'
            test[full_item] = json_text['inputs'][item]['default']
            print(f'Add {full_item}: {test[full_item]}')


def get_test_inputs(test):
    test_inputs = set([item.replace('inputs:', '') for item in test.keys() if item.startswith(
        'inputs:')])
    return test_inputs


def get_inputs(json_text):
    inputs = set(json_text['inputs'].keys())
    return inputs


def validate(json_text, key):
    required_keys = ['inputs', 'outputs', 'tests']
    for required_key in required_keys:
        if required_key not in json_text.keys():
            raise Exception(f'Required key {required_key} not in {key}')


def read_json(file_name):
    with open(file_name) as fp:
        return json.load(fp)


def write_json(file_name, text):
    with open(file_name, 'w') as fp:
        fp.write(text)


def main():
    for file_name in sys.argv[1:]:
        fix_tests(file_name)


main()
