#!/usr/bin/env python3

import argparse
import json
import re
import subprocess
import sys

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

STATUS_MAP = {
    'backlog': 'Backlog',
    'to-do': 'To Do',
    'in-progress': 'In Progress',
    'dev-input': 'Dev Input',
    'qa-input': 'QA Input',
    'verify-to-close': 'Verify To Close',
    'automated-testing-bypass': 'Automated Testing Bypass',
}


def print_json(name, data):
    print('#' * 100)
    print('#' * 100)
    print(f'# {name}')
    print('#' * 100)
    print('#' * 100)
    print(json.dumps(data, indent=2, sort_keys=True))


def get_priorities():
    r = requests.get('https://nvidia-omniverse.atlassian.net/rest/api/2/priority', headers=HEADER)
    data = r.json()
    priorities = dict((d['name'].lower().replace('*', '').
                       replace(' - ', '-').replace(' ', '-'), d['id']) for d in
                      data)
    return priorities


PRIORITY_MAP = get_priorities()


def get_issue_types():
    r = requests.get('https://nvidia-omniverse.atlassian.net/rest/api/2/issue/createmeta',
                     headers=HEADER)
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
ACTION_CHOICES = ['create', 'list', 'show', 'dump', 'delete', 'update']
parser.add_argument('action', type=str, nargs=1, help='ogn files', choices=argList(ACTION_CHOICES))

ISSUE_TYPES = get_issue_types()
parser.add_argument('-i', '--issue-type', type=str, nargs='?', choices=argList(ISSUE_TYPES.keys()),
                    required=IN_CREATE)

parser.add_argument('-k', '--keys', type=str, nargs='?')
parser.add_argument('-t', '--status', type=str, nargs='?', choices=argList(STATUS_MAP.keys()))
parser.add_argument('-p', '--priority', type=str, nargs='?', choices=argList(PRIORITY_MAP.keys()))
parser.add_argument('-c', '--comment', type=str, nargs='?', required=IN_COMMENT)
parser.add_argument('-s', '--summary', type=str, nargs='?', required=IN_CREATE)
parser.add_argument('-d', '--description', type=str, nargs='?')
parser.add_argument('-a', '--all', action='store_true', help='list closed issues too')
parser.add_argument('-m', '--assign-to-me', action='store_true', help='assign issues to me')

args = parser.parse_args()

if args.action:
    args.action = [argList(ACTION_CHOICES).find(args.action[0])]
    # print(args.action)

if args.issue_type:
    args.issue_type = argList(ISSUE_TYPES.keys()).find(args.issue_type)
    # print(args.issue_type)

if args.status:
    args.status = argList(STATUS_MAP.keys()).find(args.status)
    # print(args.status)

if args.priority:
    args.priority = argList(PRIORITY_MAP.keys()).find(args.priority)
    # print(args.priority)


def print_link(key):
    print(colored(f'https://nvidia-omniverse.atlassian.net/browse/{key}', 'cyan'))


def __get_my_issues__():
    r = requests.get(
        f'https://nvidia-omniverse.atlassian.net/rest/api/2/search?jql=assignee=currentuser()',
        headers=HEADER)
    data = r.json()
    return data['issues']


def get_account_id(key):
    user_id_q = f"https://nvidia-omniverse.atlassian.net/rest/api/2/user/assignable/search?issueKey={key}"
    response = requests.get(user_id_q, headers=HEADER)
    data = response.json()
    # print_json('USER', data)
    for user in data:
        if user['emailAddress'] == EMAIL:
            return user['accountId']
    return None


def assign_to_me(key):
    print(f"Updating the assignee to {EMAIL} for {key}")
    account_id = get_account_id(key)
    if account_id is None:
        return
    assignee = {"fields": {"assignee": {"accountId": account_id}}}
    assignee_url = f"https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}"
    response = requests.put(assignee_url, headers=HEADER, data=json.dumps(assignee))
    try:
        data = response.json()
        print_json('ASSIGN', data)
    except Exception as e:
        pass


def __assign_to_me__(keys):
    for key in keys:
        assign_to_me(key)


def __create__(issue_type, summary, description):
    # "customfield_16630": "Product Area is required."
    # product_area_name = "Animation"
    # product_area_id = 17785
    product_area_name = "Terraform"
    # product_area_id = 17689

    data = {
        "fields": {
            "project": {
                "key": PROJECT_KEY
            },
            "summary": summary,
            "description": description,
            "issuetype": {
                "name": ISSUE_TYPES[issue_type]
            },
            "customfield_16630": {
                "value": product_area_name
            }
        }
    }

    # print_json('CREATE', data)
    r = requests.post('https://nvidia-omniverse.atlassian.net/rest/api/2/issue/',
                      headers=HEADER,
                      data=json.dumps(data))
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
        assign_to_me(key)


def list_issues(issues, all):
    issues_list = []
    max_summary_length = 60

    for issue in issues:
        f = issue['fields']
        issues_list.append(
            {
                'key': issue['key'],
                'summary': f['summary'][:max_summary_length],
                'creator': f['creator']['displayName'],
                'issue-type': f['issuetype']['name'],
                'priority': f['priority']['name'],
                # 'progress': f"{f['progress']['progress']}/{f['progress']['total']}",
                'status': f['status']['name'],
                'url': f"https://nvidia-omniverse.atlassian.net/browse/{issue['key']}"
            }
        )

    issues_list = [issue for issue in issues_list if all or ('Closed' not in issue['status'] and 'Archived' not in issue['status']) ]

    print_table(issues_list, get_issue_color)


def print_table(items_list, color_func=None):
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


def __list__(all):
    issues = __get_my_issues__()
    list_issues(issues, all)


def __dump__():
    issues = __get_my_issues__()
    print_json('DUMP', issues)


def get_transition_id(key, status):
    assert status in STATUS_MAP.keys()

    r = requests.get(
        f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}/transitions?expand=transitions.fields',
        headers=HEADER)
    data = r.json()
    # print_json('PUT', data)

    to_status = STATUS_MAP[status]
    for transition in data['transitions']:
        if transition['name'] == to_status:
            return transition['id']
    raise Exception(f'transition {to_status} not found')


def __delete__(keys):
    for key in keys:
        r = requests.delete(f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}',
                            headers=HEADER)
        data = r.json()

        print_json('DELETE', data)


def get_keys_from_branch():
    command = 'git rev-parse --abbrev-ref HEAD 2> /dev/null'
    ret = subprocess.run(command, stdout=subprocess.PIPE, shell=True)
    text = ret.stdout.strip(b'\n')
    text = text.decode("utf-8")
    m = re.findall(fr'({PROJECT_KEY}-\d+)', text)
    return m


def __comment__(keys, comment):
    data = {
        "body": comment
    }

    for key in keys:
        r = requests.post(f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}/comment',
                          headers=HEADER,
                          data=json.dumps(data))
        # data = r.json()
        # print_json('COMMENT', data)
        print(f"Adding comment {comment} for {key}")
        print_link(key)


def __priority__(keys, priority):
    priority_id = PRIORITY_MAP[priority]
    data = {
        "fields": {
            "priority": {
                "id": priority_id
            }
        }
    }

    for key in keys:
        r = requests.put(f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}',
                         headers=HEADER,
                         data=json.dumps(data))
        print(f"Setting priority {priority} for {key}")
        print_link(key)


def get_transitions(key):
    r = requests.get(f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}/transitions',
                     headers=HEADER)
    data = r.json()

    transitions = dict((d['name'].lower().replace('*', '').
                        replace(' - ', '-').replace(' ', '-'), d['id']) for d in
                       data['transitions'])
    return transitions


def __status__(keys, status):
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

        requests.post(f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue'
                      f'/{key}/transitions',
                      headers=HEADER,
                      data=json.dumps(data))
        print(f"Setting status {status} for {key}")
        print_link(key)


def get_keys(keys):
    if keys is None:
        keys = get_keys_from_branch()
    else:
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
        r = requests.get(f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}',
                         headers=HEADER)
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


def main():
    keys = get_keys(args.keys)
    if args.action[0] == 'create':
        if not args.description:
            args.description = args.summary
        __create__(args.issue_type, args.summary, args.description)
    if args.action[0] == 'delete':
        __delete__(keys)
    if args.action[0] == 'update':
        if args.comment:
            __comment__(keys, args.comment)
        if args.priority:
            __priority__(keys, args.priority)
        if args.status:
            __status__(keys, args.status)
        if args.assign_to_me:
            __assign_to_me__(keys)
    if args.action[0] == 'list':
        __list__(args.all)
    if args.action[0] == 'dump':
        __dump__()
    if args.action[0] == 'show':
        __show__(keys)


main()
