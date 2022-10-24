#!/usr/bin/env python3

import argparse
import json
import re
import os
import subprocess
import sys
import functools

import requests
from termcolor import colored

API_TOKEN = 'wesKnLHOkbSkqOoIxYVrCB77'
EMAIL = 'jmancewicz@nvidia.com'

command = f'echo -n {EMAIL}:{API_TOKEN} | base64'
ret = subprocess.run(command, stdout=subprocess.PIPE, shell=True)
AUTH = ret.stdout.strip(b'\n')
AUTH = AUTH.decode("utf-8")

HEADER = {'Authorization': f'Basic {AUTH}', 'Content-Type': 'application/json'}

PROJECT_KEY = "OM"

SPRINT_ID = "customfield_10004"

STATUS_LIST = {
    'automated-testing-bypass',
    'backlog',
    'close-without-verification',
    'dev-input',
    'in-progress',
    'qa-input',
    'request-more-info',
    'to-do',
    'verify-to-close',
    'work-complete',
}

use_cache_data = True
PRIORITY_MAP = {
    'showstopper': '8',
    'p0-must-have': '7',
    'p1-should-have': '6',
    'p2-nice-to-have': '9',
    'unprioritized': '10'
}
ISSUE_TYPES = {
    'epic': 'Epic',
    'task': 'Task',
    'sub-task': 'Sub-task',
    'story': 'Story',
    'bug': 'Bug',
    'feedback': 'Feedback',
    'feature-request': 'Feature Request',
    'feature': 'Feature'
}


def print_json(name, data):
    print('#' * 100)
    print('#' * 100)
    print(f'# {name}')
    print('#' * 100)
    print('#' * 100)
    print(json.dumps(data, indent=2, sort_keys=True))


def get_priorities():
    url = 'https://nvidia-omniverse.atlassian.net/rest/api/2/priority'
    r = requests.get(url, headers=HEADER)
    data = r.json()
    priorities = dict((d['name'].lower().replace('*', '').
                       replace(' - ', '-').replace(' ', '-'), d['id']) for d in
                      data)
    return priorities


if not use_cache_data:
    PRIORITY_MAP = get_priorities()
    print(f'PRIORITY_MAP = {PRIORITY_MAP}')


def get_issue_types():
    url = 'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/createmeta'
    r = requests.get(url, headers=HEADER)
    data = r.json()
    # print_json('CREATE', data)

    for project in data['projects']:
        if project['key'] == PROJECT_KEY:
            # for i in project['issuetypes']:
            #     print_json(i['name'], i)
            return dict([(issue_type['name'].lower().replace(' ', '-'), issue_type['name']) for
                         issue_type in project['issuetypes']])

    return None


IN_CREATE = len(sys.argv) > 1 and sys.argv[1] == 'create'
IN_COMMENT = len(sys.argv) > 1 and sys.argv[1] == 'comment'


class argList(list):
    """ Allow partial matches"""

    def __contains__(self, other):
        """Check if <other> is a substring of exactly one element of <self>"""
        num = 0
        for item in self:
            if item.startswith(other):
                num += 1
            if num > 1:
                return False
        return num == 1

    def find(self, other):
        """Return the first element of <self> in which <other> can be found"""
        for item in self:
            if item.startswith(other):
                return item


parser = argparse.ArgumentParser(description='interface with jira')
ACTION_CHOICES = ['create', 'list', 'show', 'dump', 'delete', 'update', 'git']
parser.add_argument('action', type=str, nargs=1, help='ogn files', choices=argList(ACTION_CHOICES))

if not use_cache_data:
    ISSUE_TYPES = get_issue_types()
    print(f'ISSUE_TYPES = {ISSUE_TYPES}')

parser.add_argument('-i', '--issue-type', type=str, nargs='?', choices=argList(ISSUE_TYPES.keys()),
                    required=IN_CREATE)

parser.add_argument('-k', '--keys', type=str, nargs='?')
parser.add_argument('-t', '--status', type=str, nargs='?', choices=argList(STATUS_LIST))
parser.add_argument('-t', '--status', type=str, nargs='?', choices=argList(STATUS_LIST))
parser.add_argument('-p', '--priority', type=str, nargs='?', choices=argList(PRIORITY_MAP.keys()))
parser.add_argument('-c', '--comment', type=str, nargs='?', required=IN_COMMENT)
parser.add_argument('-s', '--summary', type=str, nargs='?', required=IN_CREATE)
parser.add_argument('-d', '--description', type=str, nargs='?')
parser.add_argument('-a', '--all', action='store_true', help='list closed issues too')
parser.add_argument('-m', '--assign-to-me', action='store_true', help='assign issues to me')
parser.add_argument('-n', '--dry-run', action='store_true', help='dry run')
parser.add_argument('-T', '--tag-anna', action='store_true', help='tag Anna Minx')
parser.add_argument('-P', '--parent-key', type=str, nargs='?')
parser.add_argument('-K', '--component', type=str, nargs='?')
parser.add_argument('-C', '--children-of-keys', action='store_true', help='operate on children of '
                                                                          '--keys')
parser.add_argument('-b', '--checkout', action='store_true', help='make a branch')
parser.add_argument('--commit', action='store_true', help='commit')

parser.add_argument('-R', '--recursive', action='store_true', help='include children of --keys')
parser.add_argument('-S', '--sort-by-key', action='store_true', help='sort by key not parenting')

args = parser.parse_args()

if args.action:
    args.action = [argList(ACTION_CHOICES).find(args.action[0])]
    # print(args.action)

if args.issue_type:
    args.issue_type = argList(ISSUE_TYPES.keys()).find(args.issue_type)
    # print(args.issue_type)

if args.status:
    args.status = argList(STATUS_LIST).find(args.status)
    # print(args.status)

if args.priority:
    args.priority = argList(PRIORITY_MAP.keys()).find(args.priority)
    # print(args.priority)


def print_link(key):
    print(colored(f'https://nvidia-omniverse.atlassian.net/browse/{key}', 'cyan'))


MY_ISSUES = None


def __get_my_issues__():
    global MY_ISSUES
    if MY_ISSUES is not None:
        print('USE CACHE')
        return MY_ISSUES

    url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/search?jql=assignee=currentuser() or reporter=currentuser()'
    # url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/search?jql=reporter=currentuser()'
    r = requests.get(url, headers=HEADER)
    data = r.json()
    MY_ISSUES = data['issues']
    return data['issues']


def __get_my_keys__():
    issues = __get_my_issues__()
    keys = [issue['key'] for issue in issues]
    return keys


def get_account_id(key):
    url = f"https://nvidia-omniverse.atlassian.net/rest/api/2/user/assignable/search?issueKey={key}"
    response = requests.get(url, headers=HEADER)
    data = response.json()
    # print_json('USER', data)
    for user in data:
        if user['emailAddress'] == EMAIL:
            return user['accountId']
    return None


def assign_to_me(key, dry_run):
    print(f"Updating the assignee to {EMAIL} for {key}")
    account_id = get_account_id(key)
    if account_id is None:
        return
    assignee = {"fields": {"assignee": {"accountId": account_id}}}
    assignee_url = f"https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}"

    if dry_run:
        print(f'{assignee_url}, headers={HEADER}, data={json.dumps(assignee)}')
        return

    response = requests.put(assignee_url, headers=HEADER, data=json.dumps(assignee))
    try:
        data = response.json()
        print_json('ASSIGN', data)
    except Exception as e:
        pass


def __assign_to_me__(keys, dry_run):
    for key in keys:
        assign_to_me(key, dry_run)


def __create__(issue_type, summary, description, dry_run):
    # "customfield_16630": "Product Area is required."
    # product_area_name = "Animation"
    # product_area_name = "Terraform"
    product_area_name = "Kit"

    # Product Development Cycle customfield_16709
    product_development_cycle = 'Local Dev'

    # Found IN customfield_16704
    found_in = '-'

    # Impact customfield_15702
    impact = 'Medium'

    data = {
        "fields": {
            "project": {
                "key": PROJECT_KEY
            },
            "labels": ['Deformation-Pipeline'],
            "summary": summary,
            "description": description,
            "issuetype": {
                "name": ISSUE_TYPES[issue_type]
            },
            "customfield_16630": {
                "value": product_area_name
            },
        }
    }

    if issue_type == 'epic':
        data['fields']['customfield_10006'] = summary
    if issue_type == 'bug':
        data['fields']['customfield_16704'] = [found_in]
        data['fields']['customfield_16709'] = {'value': product_development_cycle}
        data['fields']['customfield_15702'] = {'value': impact}

    url = 'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/'
    if dry_run:
        # print_json('CREATE', data)
        print(f'{url}, headers={HEADER}, data={json.dumps(data)}')
    else:
        print_json('CREATE', data)
        r = requests.post(url, headers=HEADER, data=json.dumps(data))
        data = r.json()
        # data = {
        #     "id": "922019",
        #     "key": "OM-32843",
        #     "self": "https://nvidia-omniverse.atlassian.net/rest/api/2/issue/922019"
        # }

    print_json('CREATE', data)

    if 'key' in data.keys():
        key = data['key']
        print_link(key)
        assign_to_me(key, dry_run)

    keys = [data['key']] if 'key' in data.keys() else []
    return keys


def get_name(item):
    name = item.get('displayName') if item is not None else 'None'
    name = re.sub(r'\s\(.*\)', '', name)
    return name


def make_branch_name(key, summary, issue_type):
    if issue_type.lower() not in ['bug', 'task']:
        return ''
    branch = re.sub(r'[^\w.\-]+', '-', summary).strip('-').lower()
    return f'{key}-{branch}'


def get_priority(text):
    text = text.split(' ')[0]
    text = text.replace(r'Unprioritized', '--')
    return text


def get_sprint(f):
    data = f.get(SPRINT_ID)
    if data is None or len(data) == 0:
        return "--"
    names = [d.get("name") for d in data]
    last_sprint = names[-1]
    return last_sprint


def list_issues(issues, all, sort_by_key):
    issues_list = []
    max_summary_length = 60

    for issue in issues:
        f = issue['fields']

        issues_list.append(
            {
                'key': issue['key'],
                'parent': f['parent']['key'] if 'parent' in f.keys() else 'None',
                'summary': f['summary'][:max_summary_length],
                'creator': get_name(f.get('creator')),
                'assignee': get_name(f.get('assignee')),
                'issue-type': f['issuetype']['name'],
                'priority': get_priority(f['priority']['name']),
                # 'progress': f"{f['progress']['progress']}/{f['progress']['total']}",
                'status': f['status']['name'],
                'sprint': get_sprint(f),
                'url': f"https://nvidia-omniverse.atlassian.net/browse/{issue['key']}",
                # 'branch': make_branch_name(issue.get('key'), f.get('summary'),
                #                            f['issuetype']['name']),
            }
        )

        # print(json.dumps(f, indent=4))
    issues_list = [issue for issue in issues_list if
                   all or ('Closed' not in issue['status'] and 'Archived' not in issue['status'])]

    print_table(issues_list, sort_by_key, get_issue_color)


def cmp(x, y):
    """
    Replacement for built-in function cmp that was removed in Python 3

    Compare the two objects x and y and return an integer according to
    the outcome. The return value is negative if x < y, zero if x == y
    and strictly positive if x > y.
    """
    return (x > y) - (x < y)


def cmp_parent_key(a, b):
    if a['parent'] == 'None' and b['parent'] == 'None':
        return cmp(a['key'], b['key'])

    if a['parent'] == 'None' and b['parent'] != 'None':
        if a['key'] == b['parent']:
            return -1
        return cmp(a['key'], b['parent'])

    if a['parent'] != 'None' and b['parent'] == 'None':
        if a['parent'] == b['key']:
            return 1
        return cmp(a['parent'], b['key'])

    if a['parent'] == b['parent']:
        return cmp(a['key'], b['key'])

    return cmp(a['parent'], b['parent'])


def cmp_key(a, b):
    return cmp(a['key'], b['key'])


def print_table(items_list, sort_by_key, color_func=None):
    if len(items_list) == 0:
        return
    indent_text = '' if sort_by_key else '    '
    indent = len(indent_text)

    lengths = dict()
    for item in items_list:
        for key in item:
            if key not in lengths:
                lengths[key] = [len(key)]
            extra = indent if key == 'summary' and item['parent'] != 'None' else 0
            lengths[key].append(len(item[key]) + extra)

    lengths = dict([(key, max(lengths[key])) for key in lengths.keys()])

    line = []
    for key in items_list[0].keys():
        length = len(key)
        line.append(f'{key}{" " * (lengths[key] - length)}')
    line = ' | '.join(line)
    line = line.rstrip(' ')
    print(line)

    if sort_by_key:
        items_list = sorted(items_list, key=functools.cmp_to_key(cmp_key))
    else:
        items_list = sorted(items_list, key=functools.cmp_to_key(cmp_parent_key))

    for item in items_list:
        line = []
        for key in item.keys():
            text = (indent_text if key == 'summary' and item['parent'] != 'None' else '') \
                   + item[key]

            length = len(text)
            line.append(f'{text}{" " * (lengths[key] - length)}')
        line = ' | '.join(line)
        line = line.rstrip(' ')

        color = color_func(item) if color_func is not None else 'white'
        print(colored(line, color))


def get_issue_color(issue):
    color_map = {
        'Close': 'white',
        'Backlog': 'cyan',
        'In Progress': 'green',
    }
    color = 'red'
    for key in color_map:
        if key in issue['status']:
            color = color_map[key]
    return color


def __list__(all, sort_by_key):
    issues = __get_my_issues__()
    list_issues(issues, all, sort_by_key)


def __dump__():
    issues = __get_my_issues__()
    print_json('DUMP', issues)


def __delete__(keys, dry_run):
    for key in keys:
        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}'
        if dry_run:
            print(f'{url}, headers={HEADER}')
            continue
        r = requests.delete(url, headers=HEADER)
        data = r.json()

        print_json('DELETE', data)


def get_keys_from_branch():
    command = 'git rev-parse --abbrev-ref HEAD 2> /dev/null'
    ret = subprocess.run(command, stdout=subprocess.PIPE, shell=True)
    text = ret.stdout.strip(b'\n')
    text = text.decode("utf-8")
    m = re.findall(fr'({PROJECT_KEY}-\d+)', text)
    return m


def __comment__(keys, comment, dry_run):
    data = {
        "body": comment
    }

    for key in keys:
        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}/comment'
        if dry_run:
            print(f'{url}, headers={HEADER}, data={json.dumps(data)}')
            continue
        r = requests.post(url, headers=HEADER, data=json.dumps(data))
        # data = r.json()
        # print_json('COMMENT', data)
        print(f"Adding comment {comment} for {key}")
        print_link(key)


def __tag_anna__(keys, dry_run):
    # Anna's ID
    comment = '[~accountid:5f5a4eb58d3ae70076cce255]'
    __comment__(keys, comment, dry_run)


def __priority__(keys, priority, dry_run):
    priority_id = PRIORITY_MAP[priority]
    data = {
        "fields": {
            "priority": {
                "id": priority_id
            }
        }
    }

    for key in keys:
        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}'
        if dry_run:
            print(f'{url}, headers={HEADER}, data={json.dumps(data)}')
            continue
        r = requests.put(url, headers=HEADER, data=json.dumps(data))
        print(f"Setting priority {priority} for {key}")
        print_link(key)


def __component__(keys, component, dry_run):
    # {"update": {"components": [{"add": {"name": "GAME_UI"}}, {"add": {"name": "AUDITLOG"}}]}}

    data = {
        "fields": {
            "component": [
                {
                    "add": {
                        "name": component
                    }
                }
            ]
        }
    }

    for key in keys:
        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}'
        if dry_run:
            print(f'{url}, headers={HEADER}, data={json.dumps(data)}')
            continue
        r = requests.put(url, headers=HEADER, data=json.dumps(data))
        print(f"Setting component {component} for {key}")
        print_link(key)


def __set_parent_key__(keys, parent_key, dry_run):
    data = {
        "fields": {
            "parent": {
                "key": parent_key
            }
        }
    }

    for key in keys:
        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}'
        if dry_run:
            print(f'{url}, headers={HEADER}, data={json.dumps(data)}')
            continue
        r = requests.put(url, headers=HEADER, data=json.dumps(data))
        print(f"Setting parent {parent_key} for {key}")
        print_link(key)


def get_transitions(key):
    url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}/transitions'
    r = requests.get(url, headers=HEADER)
    data = r.json()

    transitions = dict((d['name'].lower().replace('*', '').
                        replace(' - ', '-').replace(' ', '-'), d['id']) for d in
                       data['transitions'])
    return transitions


def __status__(keys, status, dry_run):
    for key in keys:
        transitions = get_transitions(key)
        if status not in transitions.keys():
            print(f'{status} not in {list(transitions.keys())} for {key}')
            continue

        transition_id = transitions[status]

        data = {
            "transition": {
                "id": transition_id
            }
        }

        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}/transitions'
        if dry_run:
            print(f'{url}, headers={HEADER}, data={json.dumps(data)}')
            continue
        requests.post(url, headers=HEADER, data=json.dumps(data))
        print(f"Setting status {status} for {key}")
        print_link(key)


def get_child_keys(keys):
    my_issues = __get_my_issues__()
    child_keys = []
    for issue in my_issues:
        if 'parent' in issue['fields'].keys() and issue['fields']['parent']['key'] in keys:
            child_keys.append(issue['key'])
    child_keys = sorted(child_keys)
    return child_keys


def get_keys(keys):
    # From the branch name
    if keys is None:
        keys = get_keys_from_branch()
        return keys

    # Parse range
    m = re.match(fr'{PROJECT_KEY}-(\d+)-{PROJECT_KEY}-(\d+)', keys)
    if m:
        key1, key2 = m.groups()
        keys = [f'{PROJECT_KEY}-{x}' for x in range(int(key1), int(key2) + 1)]
        my_keys = __get_my_keys__()
        keys = list(set(my_keys).intersection(set(keys)))
        return keys

    # Explicit list
    keys = re.findall(fr'({PROJECT_KEY}-\d+)', keys)
    return keys


def commenter(comments):
    for comment in comments:
        yield comment['author'], comment['body'], comment['created'], comment['key']


def print_comments(comments):
    for author, body, created, key in commenter(comments):
        print(f'{key} {author} {created} {"#" * 20}')
        print(colored(body, 'yellow'))
        print()


def __show__(keys):
    for key in keys:
        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}'
        r = requests.get(url, headers=HEADER)
        data = r.json()
        comments = data['fields']['comment']['comments']
        print_json('comments', comments)
        table = []
        for comment in comments:
            author = comment['author']['displayName']
            body = comment['body']
            created = comment['created']
            table.append(
                {
                    "author": author,
                    "body": body,
                    "created": created,
                    "key": key,
                }
            )

        print_comments(table)
        # print_json('COMMENT', data)
        print_link(key)


def __checkout__(keys):
    assert len(keys) == 1
    for key in keys:
        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}'
        r = requests.get(url, headers=HEADER)
        data = r.json()
        # description = data['fields']['description']
        summary = data['fields']['summary']

        branch = make_branch_name(key, summary, "Task")
        os.system(f'git checkout -b {branch}')


def __commit__(keys):
    assert len(keys) == 1
    for key in keys:
        url = f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}'
        r = requests.get(url, headers=HEADER)
        data = r.json()
        # description = data['fields']['description']
        summary = data['fields']['summary']

        comment = f'{key} {summary}'
        os.system(f'git commit -m "{comment}"')



def main():
    keys = get_keys(args.keys)

    if args.recursive:
        keys += get_child_keys(keys)
    elif args.children_of_keys:
        keys = get_child_keys(keys)

    if args.action[0] == 'delete':
        __delete__(keys, args.dry_run)

    if args.action[0] == 'create':
        if not args.description:
            args.description = args.summary
        keys = __create__(args.issue_type, args.summary, args.description, args.dry_run)
        __tag_anna__(keys, args.dry_run)
        priority = args.priority if args.priority else 'p1-should-have'
        __priority__(keys, priority, args.dry_run)

    if args.action[0] == 'update':
        if args.tag_anna:
            __tag_anna__(keys, args.dry_run)
        if args.priority:
            __priority__(keys, args.priority, args.dry_run)
        if args.component:
            __component__(keys, args.component, args.dry_run)
    if args.action[0] == 'update' or args.action[0] == 'create':
        if args.comment:
            __comment__(keys, args.comment, args.dry_run)
        if args.status:
            __status__(keys, args.status, args.dry_run)
        if args.assign_to_me:
            __assign_to_me__(keys, args.dry_run)
        if args.parent_key:
            __set_parent_key__(keys, args.parent_key, args.dry_run)

    if args.action[0] == 'list':
        __list__(args.all, args.sort_by_key)

    if args.action[0] == 'dump':
        __dump__()

    if args.action[0] == 'show':
        __show__(keys)

    if args.action[0] == 'git' or args.action[0] == 'create':
        if args.checkout:
            __checkout__(keys)

        if args.commit:
            __commit__(keys)


main()
