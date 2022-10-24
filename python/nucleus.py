import argparse
import datetime
import re
from os import listdir, getcwd
from os.path import isdir, join, exists

import omni.kit.app
import omni.kit.pipapi

omni.kit.pipapi.install("toml")
omni.kit.pipapi.install("termcolor")


def print_table(items_list):
    from termcolor import colored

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

        use_color = True
        if use_color:
            if 'platform' in item.keys():
                if item['platform'] in 'linux-x86_64':
                    line = colored(line, 'green')
                elif item['platform'] == 'windows-x86_64':
                    line = colored(line, 'blue')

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
        return (
            item.get('name'),
            item.get('platform'),
            item.get('version')[0],
            item.get('version')[1],
            item.get('version')[2]
        )

    table.sort(key=table_sorter)
    return table


def limit_versions(table):
    d = {}
    for row in table:
        key = f"{row.get('name')}-{row.get('version')[0]}-{row.get('platform')}"
        if key not in d.keys():
            d[key] = []
        d[key].append(row)

    # import json
    # print(json.dumps(table, indent=4))
    # exit()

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
    if not exists(path):
        return []
    directories = [f for f in listdir(path) if exists(join(path, f)) and isdir(join(path, f))]
    return directories


def limit_to_this_repo(table):
    path = f'{getcwd()}/source/extensions'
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


def filter_table(pattern, table):
    print(pattern)
#    print(table)
    for x in table:
        if x.get('name') is not None and pattern in x.get('name'):
            print(x.get('name'))
    table = list(filter(lambda x: x.get('name') is not None and pattern in x.get('name'), table))
    print(table)
    return table


def print_remote_extension(pattern, show_other_devs, all_versions, every_extension):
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

    table = filter_table(pattern, table)

    print_extension(table, show_other_devs, all_versions, every_extension)


def print_local_extension(pattern, show_other_devs, all_versions, every_extension):
    import glob
    import toml
    path = f'{getcwd()}/source/extensions/**/extension.toml'
    path = f'{getcwd()}/**/extension.toml'
    table = []
    for file in glob.iglob(path, recursive=True):
        data = toml.load(file)
        try:
            name = [i['name'] for i in data['python']['module'] if '.tests' not in i['name']]
        except KeyError as e:
            continue

        if len(name) == 0:
            # import json
            # print(json.dumps(data, indent=2, sort_keys=True))
            # print(f'No non-test extension found in {file}.')
            continue

        name = name[0]
        platform = 'linux-x86_64'
        if 'version' in data['package']:
            version = [int(x) for x in data['package']['version'].split('.')]
        else:
            version = 'unknown'

        authors = ' '.join(data['package']['authors']) if 'authors' in data['package'] else \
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

    table = filter_table(pattern, table)

    print_extension(table, show_other_devs, all_versions, every_extension)


import sys

print('#' * 40)
print(sys.argv)
print('#' * 40)
parser = argparse.ArgumentParser(description='interface with nucleus')
parser.add_argument('pattern', nargs='?', help='Partial extension name')
parser.add_argument('-o', '--show-other-devs', action='store_true', help='Show all developers')
parser.add_argument('-a', '--all-versions', action='store_true', help='Show all versions')
parser.add_argument('-e', '--every-extension', action='store_true', help='Show all extension')


print(sys.argv)
args = parser.parse_args()


def main():
    print('# REMOTE #')
    print_remote_extension(args.pattern, args.show_other_devs, args.all_versions,
                           args.every_extension)
    print('#' * 40)
    print('# LOCAL #')
    print_local_extension(args.pattern, args.show_other_devs, args.all_versions,
                          args.every_extension)


main()


def test():
    table = [
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                103,
                4,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Edy Susanto Lim, Xu Nie"
        },
        {
            "name": "omni.anim.wrap",
            "version": [
                102,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Edy Susanto Lim, Jiayuan Zhu, Xu Nie"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                102,
                0,
                8
            ],
            "platform": "linux-x86_64",
            "date": "07/06/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                103,
                9,
                4
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                4,
                0
            ],
            "platform": "linux-x86_64",
            "date": "12/05/2021",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                3,
                1
            ],
            "platform": "windows-x86_64",
            "date": "12/06/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.retarget.core",
            "version": [
                103,
                0,
                2
            ],
            "platform": "linux-x86_64",
            "date": "12/03/2021",
            "authors": "Lina Halper, Keenan Patterson, Sean Taylor"
        },
        {
            "name": "omni.anim.jiggle",
            "version": [
                103,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.wrap",
            "version": [
                103,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "09/29/2021",
            "authors": "Edy Susanto Lim, Jiayuan Zhu, Xu Nie"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                10
            ],
            "platform": "windows-x86_64",
            "date": "03/16/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                102,
                4,
                7
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                102,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                3,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                6,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                103,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "09/09/2021",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                102,
                0,
                6
            ],
            "platform": "windows-x86_64",
            "date": "06/16/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                102,
                7,
                1
            ],
            "platform": "linux-x86_64",
            "date": "05/22/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "08/18/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                101,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "03/08/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                10
            ],
            "platform": "windows-x86_64",
            "date": "01/22/2022",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                103,
                1,
                6
            ],
            "platform": "linux-x86_64",
            "date": "09/29/2021",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                1,
                2,
                0
            ],
            "platform": "windows-x86_64",
            "date": "03/23/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.converter",
            "version": [
                101,
                0,
                10
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                102,
                0,
                6
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                5,
                3
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                103,
                9,
                6
            ],
            "platform": "linux-x86_64",
            "date": "09/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                103,
                4,
                4
            ],
            "platform": "windows-x86_64",
            "date": "12/14/2021",
            "authors": "Edy Susanto Lim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                17
            ],
            "platform": "windows-x86_64",
            "date": "04/12/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                102,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                4,
                0
            ],
            "platform": "linux-x86_64",
            "date": "11/25/2021",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                0,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                101,
                5,
                0
            ],
            "platform": "linux-x86_64",
            "date": "05/06/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                102,
                4,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.face",
            "version": [
                103,
                0,
                1
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Jaewoo Seo"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                101,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "03/08/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                101,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "03/30/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                103,
                4,
                1
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                102,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "06/11/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                11
            ],
            "platform": "windows-x86_64",
            "date": "01/28/2022",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.deform_visualizer",
            "version": [
                102,
                0,
                5
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                3,
                3
            ],
            "platform": "linux-x86_64",
            "date": "09/09/2021",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                7
            ],
            "platform": "windows-x86_64",
            "date": "03/02/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                102,
                4,
                4
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                3,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                102,
                3,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.player",
            "version": [
                102,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                103,
                0,
                8
            ],
            "platform": "linux-x86_64",
            "date": "07/20/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                1,
                2
            ],
            "platform": "linux-x86_64",
            "date": "09/16/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "11/09/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                5,
                2
            ],
            "platform": "linux-x86_64",
            "date": "01/12/2022",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                101,
                0,
                3
            ],
            "platform": "linux-x86_64",
            "date": "02/19/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                6,
                1
            ],
            "platform": "linux-x86_64",
            "date": "02/09/2022",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                102,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "06/10/2021",
            "authors": "Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                9
            ],
            "platform": "windows-x86_64",
            "date": "03/15/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.clips",
            "version": [
                101,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "03/08/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                101,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "02/16/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.graph",
            "version": [
                103,
                0,
                6
            ],
            "platform": "linux-x86_64",
            "date": "02/09/2022",
            "authors": "Michael Buttner"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                6,
                0
            ],
            "platform": "linux-x86_64",
            "date": "01/30/2022",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                102,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                0,
                12
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.retarget.core",
            "version": [
                103,
                0,
                3
            ],
            "platform": "linux-x86_64",
            "date": "12/10/2021",
            "authors": "Lina Halper, Keenan Patterson, Sean Taylor"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                102,
                4,
                5
            ],
            "platform": "linux-x86_64",
            "date": "07/01/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                101,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "02/16/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.face",
            "version": [
                103,
                0,
                0
            ],
            "platform": "linux-x86_64",
            "date": "09/18/2021",
            "authors": "Jaewoo Seo"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                0,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.wrap",
            "version": [
                103,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Edy Susanto Lim, Jiayuan Zhu, Xu Nie"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                102,
                0,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.window.timeline",
            "version": [
                104,
                5,
                1
            ],
            "platform": "windows-x86_64",
            "date": "02/08/2022",
            "authors": "Gang Zeng, Chase Telegin"
        },
        {
            "name": "omni.anim.window.timeline",
            "version": [
                103,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "12/20/2021",
            "authors": "Gang Zeng, Chase Telegin"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                102,
                1,
                3
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                101,
                0,
                6
            ],
            "platform": "windows-x86_64",
            "date": "05/12/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                101,
                0,
                5
            ],
            "platform": "linux-x86_64",
            "date": "05/14/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                1,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.recorder",
            "version": [
                102,
                0,
                9
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Frank Zhang"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                101,
                0,
                4
            ],
            "platform": "linux-x86_64",
            "date": "02/19/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                103,
                1,
                3
            ],
            "platform": "linux-x86_64",
            "date": "09/16/2021",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                103,
                4,
                3
            ],
            "platform": "windows-x86_64",
            "date": "09/20/2021",
            "authors": "Edy Susanto Lim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                9
            ],
            "platform": "linux-x86_64",
            "date": "01/28/2022",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                103,
                1,
                4
            ],
            "platform": "linux-x86_64",
            "date": "08/16/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                103,
                0,
                9
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                4,
                1
            ],
            "platform": "linux-x86_64",
            "date": "01/12/2022",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                102,
                0,
                25
            ],
            "platform": "windows-x86_64",
            "date": "05/12/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                102,
                3,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Edy Susanto Lim, Xu Nie"
        },
        {
            "name": "omni.anim.graph",
            "version": [
                103,
                0,
                1
            ],
            "platform": "linux-x86_64",
            "date": "01/01/2022",
            "authors": "Michael Buttner"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                103,
                9,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                4,
                1
            ],
            "platform": "linux-x86_64",
            "date": "12/06/2021",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                101,
                0,
                5
            ],
            "platform": "windows-x86_64",
            "date": "03/16/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                101,
                0,
                0
            ],
            "platform": "windows-x86_64",
            "date": "03/28/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                103,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "09/09/2021",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                102,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Edy Susanto Lim, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.player",
            "version": [
                103,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                101,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "03/02/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                4,
                1
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                3,
                1
            ],
            "platform": "linux-x86_64",
            "date": "11/24/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                12
            ],
            "platform": "windows-x86_64",
            "date": "03/30/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.window.timeline",
            "version": [
                103,
                5,
                1
            ],
            "platform": "windows-x86_64",
            "date": "02/08/2022",
            "authors": "Gang Zeng, Chase Telegin"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                101,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "05/06/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                103,
                3,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Edy Susanto Lim, Xu Nie"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                103,
                3,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                102,
                7,
                5
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "07/05/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.jiggle",
            "version": [
                102,
                1,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                3,
                4
            ],
            "platform": "linux-x86_64",
            "date": "09/16/2021",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                25
            ],
            "platform": "windows-x86_64",
            "date": "04/30/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                103,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                102,
                2,
                4
            ],
            "platform": "linux-x86_64",
            "date": "12/01/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                103,
                1,
                5
            ],
            "platform": "linux-x86_64",
            "date": "09/22/2021",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                102,
                9,
                4
            ],
            "platform": "linux-x86_64",
            "date": "07/01/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                103,
                9,
                5
            ],
            "platform": "linux-x86_64",
            "date": "08/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                2
            ],
            "platform": "linux-x86_64",
            "date": "11/23/2021",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                102,
                0,
                4
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.recorder",
            "version": [
                103,
                0,
                8
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Frank Zhang"
        },
        {
            "name": "omni.anim.clips",
            "version": [
                103,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                104,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.jiggle",
            "version": [
                102,
                1,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.aimConstraint",
            "version": [
                103,
                2,
                2
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Charles Zhou"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                102,
                2,
                4
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                24
            ],
            "platform": "windows-x86_64",
            "date": "04/28/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                103,
                4,
                5
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                102,
                9,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                1,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.converter",
            "version": [
                103,
                0,
                10
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.recorder",
            "version": [
                103,
                0,
                9
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Frank Zhang"
        },
        {
            "name": "omni.anim.window.timeline",
            "version": [
                103,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "11/26/2021",
            "authors": "Gang Zeng, Chase Telegin"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                3,
                6
            ],
            "platform": "linux-x86_64",
            "date": "10/19/2021",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                103,
                4,
                7
            ],
            "platform": "linux-x86_64",
            "date": "08/09/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                102,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/08/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                103,
                0,
                7
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                102,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.recorder",
            "version": [
                103,
                0,
                11
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Frank Zhang"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "09/29/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.clips",
            "version": [
                103,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                4,
                0
            ],
            "platform": "linux-x86_64",
            "date": "08/09/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                102,
                7,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.recorder",
            "version": [
                102,
                0,
                8
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Frank Zhang"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                6
            ],
            "platform": "linux-x86_64",
            "date": "12/19/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                101,
                0,
                8
            ],
            "platform": "linux-x86_64",
            "date": "05/14/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                102,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                103,
                0,
                6
            ],
            "platform": "windows-x86_64",
            "date": "10/06/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.aimConstraint",
            "version": [
                102,
                1,
                1
            ],
            "platform": "windows-x86_64",
            "date": "07/20/2021",
            "authors": "Charles Zhou"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "09/10/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                3,
                1
            ],
            "platform": "linux-x86_64",
            "date": "09/13/2021",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                103,
                4,
                4
            ],
            "platform": "linux-x86_64",
            "date": "07/01/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.retarget.core",
            "version": [
                103,
                0,
                1
            ],
            "platform": "linux-x86_64",
            "date": "11/11/2021",
            "authors": "Lina Halper, Keenan Patterson, Sean Taylor"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                102,
                5,
                0
            ],
            "platform": "windows-x86_64",
            "date": "05/12/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                102,
                9,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/11/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                103,
                0,
                27
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                101,
                2,
                0
            ],
            "platform": "windows-x86_64",
            "date": "04/24/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.wrap",
            "version": [
                102,
                2,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Edy Susanto Lim, Jiayuan Zhu, Xu Nie"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                102,
                1,
                4
            ],
            "platform": "linux-x86_64",
            "date": "07/28/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.jiggle",
            "version": [
                102,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                9
            ],
            "platform": "windows-x86_64",
            "date": "01/21/2022",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.converter",
            "version": [
                101,
                0,
                5
            ],
            "platform": "windows-x86_64",
            "date": "03/08/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                102,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                103,
                0,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                6,
                1
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.aimConstraint",
            "version": [
                102,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "07/08/2021",
            "authors": "Charles Zhou"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                2,
                0
            ],
            "platform": "windows-x86_64",
            "date": "10/29/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                103,
                4,
                8
            ],
            "platform": "linux-x86_64",
            "date": "09/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                102,
                1,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                103,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "07/08/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                103,
                4,
                9
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                103,
                9,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/01/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/25/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                27
            ],
            "platform": "windows-x86_64",
            "date": "05/19/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                103,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                102,
                7,
                3
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                102,
                3,
                2
            ],
            "platform": "linux-x86_64",
            "date": "09/16/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "08/30/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                5,
                2
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                5,
                0
            ],
            "platform": "linux-x86_64",
            "date": "12/20/2021",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                103,
                0,
                6
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                101,
                7,
                0
            ],
            "platform": "linux-x86_64",
            "date": "05/06/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                102,
                3,
                0
            ],
            "platform": "windows-x86_64",
            "date": "06/03/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.graph",
            "version": [
                103,
                0,
                2
            ],
            "platform": "linux-x86_64",
            "date": "01/19/2022",
            "authors": "Michael Buttner"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                102,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "06/10/2021",
            "authors": "Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.converter",
            "version": [
                103,
                0,
                11
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.player",
            "version": [
                101,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "03/08/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.recorder",
            "version": [
                101,
                0,
                6
            ],
            "platform": "linux-x86_64",
            "date": "03/25/2021",
            "authors": "Frank Zhang"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                1,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/16/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                104,
                1,
                6
            ],
            "platform": "linux-x86_64",
            "date": "02/02/2022",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                103,
                3,
                3
            ],
            "platform": "linux-x86_64",
            "date": "10/06/2021",
            "authors": "Edy Susanto Lim, Xu Nie"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                103,
                0,
                28
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                5,
                0
            ],
            "platform": "linux-x86_64",
            "date": "09/29/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                16
            ],
            "platform": "windows-x86_64",
            "date": "04/09/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                103,
                1,
                0
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                4,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                103,
                7,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                103,
                7,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "07/23/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                102,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "08/10/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                101,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                21
            ],
            "platform": "windows-x86_64",
            "date": "04/16/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                101,
                0,
                5
            ],
            "platform": "windows-x86_64",
            "date": "03/08/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                102,
                0,
                10
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                14
            ],
            "platform": "windows-x86_64",
            "date": "04/06/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                102,
                2,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                102,
                0,
                9
            ],
            "platform": "windows-x86_64",
            "date": "07/20/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.graph",
            "version": [
                103,
                0,
                5
            ],
            "platform": "linux-x86_64",
            "date": "02/02/2022",
            "authors": "Michael Buttner"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                3,
                7
            ],
            "platform": "linux-x86_64",
            "date": "11/24/2021",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                4,
                1
            ],
            "platform": "linux-x86_64",
            "date": "08/14/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                7
            ],
            "platform": "linux-x86_64",
            "date": "01/10/2022",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.timeline",
            "version": [
                103,
                0,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Jihui Shentu"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                102,
                0,
                7
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                0,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "12/02/2020",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                103,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                102,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "05/27/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                6,
                0
            ],
            "platform": "windows-x86_64",
            "date": "01/30/2022",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.clips",
            "version": [
                102,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "05/12/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                103,
                3,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Edy Susanto Lim, Xu Nie"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                101,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "08/10/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                4,
                2
            ],
            "platform": "linux-x86_64",
            "date": "08/29/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                22
            ],
            "platform": "windows-x86_64",
            "date": "04/22/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                102,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "06/04/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                19
            ],
            "platform": "windows-x86_64",
            "date": "04/14/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                103,
                3,
                0
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                102,
                4,
                2
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                102,
                7,
                4
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                103,
                1,
                5
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                101,
                0,
                3
            ],
            "platform": "windows-x86_64",
            "date": "06/12/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                101,
                2,
                3
            ],
            "platform": "linux-x86_64",
            "date": "02/17/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                11
            ],
            "platform": "windows-x86_64",
            "date": "03/24/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                2,
                3
            ],
            "platform": "linux-x86_64",
            "date": "11/22/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                102,
                0,
                5
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.clips",
            "version": [
                102,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                102,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "06/10/2021",
            "authors": "Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                102,
                4,
                0
            ],
            "platform": "linux-x86_64",
            "date": "07/13/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.wrap",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Edy Susanto Lim, Jiayuan Zhu, Xu Nie"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                102,
                4,
                6
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                101,
                0,
                7
            ],
            "platform": "linux-x86_64",
            "date": "05/06/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.player",
            "version": [
                103,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.retarget.core",
            "version": [
                103,
                0,
                6
            ],
            "platform": "linux-x86_64",
            "date": "01/24/2022",
            "authors": "Lina Halper, Keenan Patterson, Sean Taylor"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                103,
                0,
                5
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                102,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                3,
                2
            ],
            "platform": "linux-x86_64",
            "date": "10/22/2021",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                103,
                5,
                0
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Edy Susanto Lim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.recorder",
            "version": [
                103,
                0,
                10
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Frank Zhang"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                102,
                0,
                11
            ],
            "platform": "windows-x86_64",
            "date": "07/22/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                103,
                10,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/09/2022",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "11/11/2021",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/25/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                102,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "07/28/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.aimConstraint",
            "version": [
                103,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Charles Zhou"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                102,
                0,
                26
            ],
            "platform": "linux-x86_64",
            "date": "06/02/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                7
            ],
            "platform": "windows-x86_64",
            "date": "12/14/2021",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                102,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "06/04/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deform_visualizer",
            "version": [
                102,
                0,
                4
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                8
            ],
            "platform": "windows-x86_64",
            "date": "03/08/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                23
            ],
            "platform": "windows-x86_64",
            "date": "04/23/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                102,
                7,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                103,
                1,
                2
            ],
            "platform": "linux-x86_64",
            "date": "09/16/2021",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                1,
                1,
                1
            ],
            "platform": "windows-x86_64",
            "date": "02/11/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                102,
                0,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "11/03/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "08/19/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                102,
                3,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/01/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.clips",
            "version": [
                101,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "05/12/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                4
            ],
            "platform": "linux-x86_64",
            "date": "10/08/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                102,
                0,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "12/05/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                101,
                0,
                5
            ],
            "platform": "linux-x86_64",
            "date": "05/14/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.deform.shared",
            "version": [
                103,
                3,
                5
            ],
            "platform": "linux-x86_64",
            "date": "09/29/2021",
            "authors": "Edy Susanto Lim, Tae-Yong Kim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                20
            ],
            "platform": "windows-x86_64",
            "date": "04/15/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                6
            ],
            "platform": "windows-x86_64",
            "date": "12/10/2021",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.wrap",
            "version": [
                101,
                0,
                8
            ],
            "platform": "linux-x86_64",
            "date": "05/14/2021",
            "authors": "Edy Susanto Lim, Jiayuan Zhu, Xu Nie"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                103,
                4,
                0
            ],
            "platform": "windows-x86_64",
            "date": "07/13/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                102,
                3,
                5
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.wrap",
            "version": [
                103,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Edy Susanto Lim, Jiayuan Zhu, Xu Nie"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                102,
                9,
                6
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                102,
                0,
                12
            ],
            "platform": "linux-x86_64",
            "date": "06/02/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                3,
                3
            ],
            "platform": "linux-x86_64",
            "date": "10/29/2021",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.aimConstraint",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Charles Zhou"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "09/10/2021",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                102,
                0,
                28
            ],
            "platform": "linux-x86_64",
            "date": "07/06/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                18
            ],
            "platform": "windows-x86_64",
            "date": "04/13/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.retarget.core",
            "version": [
                103,
                0,
                7
            ],
            "platform": "linux-x86_64",
            "date": "01/25/2022",
            "authors": "Lina Halper, Keenan Patterson, Sean Taylor"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                103,
                3,
                2
            ],
            "platform": "linux-x86_64",
            "date": "10/06/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.graph",
            "version": [
                103,
                0,
                4
            ],
            "platform": "linux-x86_64",
            "date": "01/25/2022",
            "authors": "Michael Buttner"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                102,
                4,
                3
            ],
            "platform": "windows-x86_64",
            "date": "12/14/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.converter",
            "version": [
                101,
                0,
                9
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                101,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "03/08/2021",
            "authors": "Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                102,
                9,
                3
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                102,
                9,
                5
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "10/19/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                102,
                4,
                1
            ],
            "platform": "windows-x86_64",
            "date": "07/15/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                102,
                0,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                101,
                1,
                0
            ],
            "platform": "windows-x86_64",
            "date": "04/22/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.jiggle",
            "version": [
                103,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                12
            ],
            "platform": "windows-x86_64",
            "date": "02/01/2022",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                103,
                5,
                1
            ],
            "platform": "linux-x86_64",
            "date": "10/05/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                1,
                3
            ],
            "platform": "windows-x86_64",
            "date": "09/16/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                102,
                2,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/21/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                13
            ],
            "platform": "windows-x86_64",
            "date": "02/09/2022",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                3,
                4
            ],
            "platform": "linux-x86_64",
            "date": "11/03/2021",
            "authors": "Xu Nie, Jiayuan Zhu, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                8
            ],
            "platform": "linux-x86_64",
            "date": "01/12/2022",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                5,
                0
            ],
            "platform": "windows-x86_64",
            "date": "12/20/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.retarget.core",
            "version": [
                103,
                0,
                5
            ],
            "platform": "linux-x86_64",
            "date": "01/21/2022",
            "authors": "Lina Halper, Keenan Patterson, Sean Taylor"
        },
        {
            "name": "omni.anim.window.timeline",
            "version": [
                103,
                5,
                0
            ],
            "platform": "windows-x86_64",
            "date": "12/21/2021",
            "authors": "Gang Zeng, Chase Telegin"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                102,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.weight_objects",
            "version": [
                103,
                7,
                3
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                104,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.graph",
            "version": [
                103,
                0,
                3
            ],
            "platform": "linux-x86_64",
            "date": "01/24/2022",
            "authors": "Michael Buttner"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                103,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.jiggle",
            "version": [
                103,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                26
            ],
            "platform": "windows-x86_64",
            "date": "05/18/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                102,
                0,
                5
            ],
            "platform": "windows-x86_64",
            "date": "07/20/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.converter",
            "version": [
                103,
                0,
                9
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                103,
                0,
                29
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2022",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                102,
                1,
                5
            ],
            "platform": "linux-x86_64",
            "date": "12/01/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.aimConstraint",
            "version": [
                103,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "07/08/2021",
            "authors": "Charles Zhou"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                3,
                2
            ],
            "platform": "linux-x86_64",
            "date": "01/12/2022",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.shared",
            "version": [
                102,
                3,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Xu Nie, Joe Mancewicz, Edy Susanto Lim, Lina Halper"
        },
        {
            "name": "omni.anim.clips",
            "version": [
                101,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "03/02/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                103,
                9,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                5
            ],
            "platform": "linux-x86_64",
            "date": "11/12/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                102,
                2,
                0
            ],
            "platform": "windows-x86_64",
            "date": "05/12/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                103,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.deform.skin",
            "version": [
                103,
                1,
                4
            ],
            "platform": "linux-x86_64",
            "date": "09/21/2021",
            "authors": "Jaewoo Seo, Frank Zhang"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                103,
                5,
                1
            ],
            "platform": "windows-x86_64",
            "date": "02/08/2022",
            "authors": "Edy Susanto Lim, Jaewoo Seo"
        },
        {
            "name": "omni.anim.window.timeline",
            "version": [
                103,
                0,
                3
            ],
            "platform": "linux-x86_64",
            "date": "12/09/2021",
            "authors": "Gang Zeng, Chase Telegin"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                101,
                1,
                0
            ],
            "platform": "linux-x86_64",
            "date": "05/06/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                102,
                0,
                29
            ],
            "platform": "windows-x86_64",
            "date": "07/21/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                102,
                0,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/16/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                101,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "03/15/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.deltaBlend",
            "version": [
                103,
                4,
                2
            ],
            "platform": "linux-x86_64",
            "date": "02/08/2022",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                5
            ],
            "platform": "linux-x86_64",
            "date": "12/09/2021",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.retarget",
            "version": [
                103,
                0,
                4
            ],
            "platform": "linux-x86_64",
            "date": "12/03/2021",
            "authors": "Lina Halper, Sean Taylor"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                102,
                1,
                4
            ],
            "platform": "windows-x86_64",
            "date": "08/16/2021",
            "authors": "Jiayuan Zhu"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                103,
                2,
                3
            ],
            "platform": "linux-x86_64",
            "date": "10/07/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                102,
                4,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.skelJoint",
            "version": [
                102,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "08/05/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.retarget.core",
            "version": [
                103,
                0,
                4
            ],
            "platform": "linux-x86_64",
            "date": "01/12/2022",
            "authors": "Lina Halper, Keenan Patterson, Sean Taylor"
        },
        {
            "name": "omni.anim.deform_visualizer",
            "version": [
                103,
                0,
                3
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                103,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Edy Susanto Lim, Xu Nie"
        },
        {
            "name": "omni.anim.deltaMush",
            "version": [
                103,
                9,
                7
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                103,
                4,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/15/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                102,
                1,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/14/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                102,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.player",
            "version": [
                102,
                0,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.timesample_editor",
            "version": [
                101,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2021",
            "authors": "Frank Zhang, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                103,
                4,
                2
            ],
            "platform": "windows-x86_64",
            "date": "07/15/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                101,
                0,
                13
            ],
            "platform": "windows-x86_64",
            "date": "04/02/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.retarget.core",
            "version": [
                103,
                0,
                8
            ],
            "platform": "linux-x86_64",
            "date": "01/30/2022",
            "authors": "Lina Halper, Keenan Patterson, Sean Taylor"
        },
        {
            "name": "omni.anim.graph_tests",
            "version": [
                103,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "01/28/2022",
            "authors": "Frank Zhang<frzhang@nvidia.com>"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                102,
                2,
                1
            ],
            "platform": "linux-x86_64",
            "date": "06/30/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.deform_visualizer",
            "version": [
                103,
                0,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.magnet",
            "version": [
                103,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.deform_visualizer",
            "version": [
                103,
                0,
                4
            ],
            "platform": "linux-x86_64",
            "date": "02/04/2022",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                103,
                5,
                0
            ],
            "platform": "linux-x86_64",
            "date": "02/09/2022",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                0,
                2
            ],
            "platform": "windows-x86_64",
            "date": "06/17/2021",
            "authors": "Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.wrap",
            "version": [
                102,
                2,
                0
            ],
            "platform": "linux-x86_64",
            "date": "06/01/2021",
            "authors": "Edy Susanto Lim, Jiayuan Zhu, Xu Nie"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                101,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "05/05/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.curve_editor",
            "version": [
                103,
                1,
                1
            ],
            "platform": "linux-x86_64",
            "date": "09/13/2021",
            "authors": "Bo Rong"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                101,
                3,
                0
            ],
            "platform": "windows-x86_64",
            "date": "06/01/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.deform_visualizer",
            "version": [
                102,
                0,
                2
            ],
            "platform": "linux-x86_64",
            "date": "06/03/2021",
            "authors": "Tae-Yong Kim"
        },
        {
            "name": "omni.anim.toolbox",
            "version": [
                101,
                1,
                1
            ],
            "platform": "windows-x86_64",
            "date": "04/22/2021",
            "authors": "Edy Susanto Lim"
        },
        {
            "name": "omni.anim.curve",
            "version": [
                103,
                2,
                2
            ],
            "platform": "linux-x86_64",
            "date": "09/02/2021",
            "authors": "Jiayuan Zhu, Bo Rong, Tae-Yong Kim"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                103,
                4,
                6
            ],
            "platform": "linux-x86_64",
            "date": "07/29/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.camera_tool",
            "version": [
                102,
                0,
                27
            ],
            "platform": "windows-x86_64",
            "date": "06/16/2021",
            "authors": "Tae-Yong Kim, Jiayuan Zhu, Bo Rong"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                103,
                4,
                3
            ],
            "platform": "linux-x86_64",
            "date": "06/21/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.prox",
            "version": [
                102,
                4,
                3
            ],
            "platform": "linux-x86_64",
            "date": "06/16/2021",
            "authors": "Joe Mancewicz"
        },
        {
            "name": "omni.anim.bundle",
            "version": [
                102,
                0,
                4
            ],
            "platform": "windows-x86_64",
            "date": "05/12/2021",
            "authors": "Tae-Yong Kim, Zach Corse"
        },
        {
            "name": "omni.anim.pinConstraint",
            "version": [
                102,
                3,
                1
            ],
            "platform": "linux-x86_64",
            "date": "07/03/2021",
            "authors": "Edy Susanto Lim, Xu Nie"
        },
        {
            "name": "omni.anim.clips",
            "version": [
                101,
                0,
                1
            ],
            "platform": "windows-x86_64",
            "date": "02/03/2021",
            "authors": "Peter Shipkov, Jiayuan Zhu"
        },
        {
            "name": "omni.anim.xform_constraints",
            "version": [
                102,
                3,
                0
            ],
            "platform": "linux-x86_64",
            "date": "07/07/2021",
            "authors": "Xu Nie"
        },
        {
            "name": "omni.anim.keyFramer",
            "version": [
                102,
                1,
                2
            ],
            "platform": "linux-x86_64",
            "date": "07/08/2021",
            "authors": "Jiayuan Zhu"
        }
    ]

    table = sort_table(table)
    for i, row in enumerate(table):
        table[i]['version'] = str_version(row['version'])
    print_table(table)

# test()
