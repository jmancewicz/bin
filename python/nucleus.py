import argparse
import datetime
import json
import re
from os import listdir
from os.path import isdir, join

import omni.kit.app


def print_table(items_list):
    lengths = dict()
    for item in items_list:
        for key in item:
            if key not in lengths:
                lengths[key] = []
            lengths[key].append(len(item[key]))
    lengths = dict([(key, max(lengths[key])) for key in lengths.keys()])
    for item in items_list:
        line = []
        for key in item.keys():
            length = len(item[key])
            line.append(f'{item[key]}{" " * (lengths[key] - length)}')
        line = ' | '.join(line)
        line = f'| {line} |'
        print(line)


def get_platform(ext_d):
    path = ext_d['configPath']
    m = re.match(r'_build/(\w+)/release', path)
    if m:
        return m.group(1)

    m = re.match(r'_build/(\w+)/release', path)
    if m:
        return m.group(1)

    m = re.match(r'\w+:/', path)
    if m:
        return 'windows-x86_64'

    m = re.match(r'/', path)
    if m:
        return 'linux-x86_64'

    return 'undetermined'


def get_version(e):
    version = e['version']
    version = version[:3]
    return version


def str_version(version):
    version = '.'.join([str(v) for v in version])
    return version


def get_authors(ext_d):
    if 'authors' in ext_d['package']:
        authors = ext_d['package']['authors']
        authors = ', '.join(authors)
        return authors
    return 'unknown'


def get_name(ext_d):
    return ext_d['package']['name']


def get_date(ext_d):
    if 'publishDate' in ext_d['package']:
        return ext_d['package']['publishDate']

    if 'publish' in ext_d['package'] and 'date' in ext_d['package']['publish']:
        return ext_d['package']['publish']['date']
    return 0


def str_date(date_ordinal):
    d = datetime.datetime.utcfromtimestamp(date_ordinal)
    return d.strftime("%m/%d/%Y")


def sort_table(table):
    def table_sorter(item):
        return (item.get('name'),
                item.get('platform'),
                item.get('version')[0],
                item.get('version')[2],
                item.get('version')[1])

    table.sort(key=table_sorter)
    return table


def limit_versions(table):
    d = {}
    for row in table:
        key = f"{row.get('name')}-{row.get('version')[0]}-{row.get('platform')}"
        if key not in d.keys():
            d[key] = []
        d[key].append(row)

    out = []
    for key in d.keys():
        s = sort_table(d[key])
        out.append(s[-1])
    return out


def remove_emails(table):
    for i, row in enumerate(table):
        table[i]['authors'] = re.sub(r' <[^>]*>', '', row['authors'])
    return table


def limit_to_mine(table):
    limited = [row for row in table if 'Mancewicz' in row['authors']]
    return limited


def get_local_extensions(path):
    directories = [f for f in listdir(path) if isdir(join(path, f))]
    return directories


def limit_to_this_repo(table):
    path = '/home/jmancewicz/dev/animation-tools/source/extensions'
    local_extensions = get_local_extensions(path)
    limited = [row for row in table if row['name'] in local_extensions]
    return limited


def print_extension(table, show_other_devs, all_versions, every_extension):
    table = remove_emails(table)
    if not every_extension:
        table = limit_to_this_repo(table)
    if not all_versions:
        table = limit_versions(table)
    if not show_other_devs:
        table = limit_to_mine(table)
    table = sort_table(table)
    for i, row in enumerate(table):
        table[i]['version'] = str_version(row['version'])
    print_table(table)


def print_remote_extension(show_other_devs, all_versions, every_extension):
    manager = omni.kit.app.get_app().get_extension_manager()
    manager.sync_registry()
    table = []
    for e in manager.get_registry_extensions():
        ext_id = e["id"]
        ext_d = manager.get_registry_extension_dict(ext_id).get_dict()
        name = get_name(ext_d)
        platform = get_platform(ext_d)
        version = get_version(e)
        # version = str_version(version)
        authors = get_authors(ext_d)
        date_ordinal = get_date(ext_d)
        date_str = str_date(date_ordinal)
        table.append(
            {
                'name': name,
                'version': version,
                'platform': platform,
                'date': date_str,
                'authors': authors,
            }
        )
    print_extension(table, show_other_devs, all_versions, every_extension)


def print_local_extension(show_other_devs, all_versions, every_extension):
    import glob
    import toml
    path = '/home/jmancewicz/dev/animation-tools/source/extensions/**/extension.toml'
    table = []
    for file in glob.iglob(path, recursive=True):
        data = toml.load(file)
        # print(json.dumps(data, indent=2, sort_keys=True))
        name = [i['name'] for i in data['python']['module'] if '.tests' not in i['name']]
        name = name[0]
        platform = 'unknown'
        version = [int(x) for x in data['package']['version'].split('.')]
        authors = ' ' .join(data['package']['authors']) if 'authors' in data['package'] else \
            'unknown'
        date_str = '--/--/--'
        table.append(
            {
                'name': name,
                'version': version,
                'platform': platform,
                'date': date_str,
                'authors': authors,
            }
        )
    print_extension(table, show_other_devs, all_versions, every_extension)


import sys

print('#' * 40)
print(sys.argv)
print('#' * 40)
parser = argparse.ArgumentParser(description='interface with nucleus')
parser.add_argument('-o', '--show-other-devs', action='store_true', help='Show all developers')
parser.add_argument('-a', '--all-versions', action='store_true', help='Show all versions')
parser.add_argument('-e', '--every-extension', action='store_true', help='Show all extension')

args = parser.parse_args()


def main():
    print_remote_extension(args.show_other_devs, args.all_versions, args.every_extension)
    print('#' * 40)
    print_local_extension(args.show_other_devs, args.all_versions, args.every_extension)


main()
