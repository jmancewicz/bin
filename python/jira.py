#!/usr/bin/env python3

import argparse
import json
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
}

MY_EMAIL = 'jmancewicz@nvidia.com'


def print_json(name, data):
    print('#' * 100)
    print('#' * 100)
    print(f'# {name}')
    print('#' * 100)
    print('#' * 100)
    print(json.dumps(data, indent=2, sort_keys=True))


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


IN_CREATE = sys.argv[1] == 'create'
IN_EDIT = sys.argv[1] == 'edit'

parser = argparse.ArgumentParser(description='interface with jira')
ACTION_CHOICES = ['create', 'list', 'show', 'edit', 'dump', 'delete']
parser.add_argument('action', type=str, nargs=1, help='ogn files', choices=ACTION_CHOICES)

ISSUE_TYPES = get_issue_types()
print(ISSUE_TYPES)
parser.add_argument('-i', '--issue-type', type=str, nargs='?', choices=ISSUE_TYPES.keys(),
                    required=IN_CREATE)

parser.add_argument('-k', '--key', type=str, nargs='?', required=IN_EDIT)
parser.add_argument('-t', '--status', type=str, nargs='?', choices=STATUS_MAP.keys())
parser.add_argument('-m', '--comment', type=str, nargs='?')
parser.add_argument('-s', '--summary', type=str, nargs='?', required=IN_CREATE)
parser.add_argument('-d', '--description', type=str, nargs='?', required=IN_CREATE)
parser.add_argument('-a', '--all', action='store_true', help='list closed issues too')

args = parser.parse_args()


def __get_my_issues__():
    r = requests.get(
        f'https://nvidia-omniverse.atlassian.net/rest/api/2/search?jql=assignee=currentuser()',
        headers=HEADER)
    data = r.json()
    return data['issues']


def get_account_id(key):
    print("-----------getting the assigne ID")
    user_id_q = f"https://nvidia-omniverse.atlassian.net/rest/api/2/user/assignable/search?issueKey={key}"
    response = requests.get(user_id_q, headers=HEADER)
    data = response.json()
    # print_json('USER', data)
    for user in data:
        if user['emailAddress'] == MY_EMAIL:
            return user['accountId']
    return None


def assign_to_me(key):
    print("updating the assignee")
    account_id = get_account_id(key)
    if account_id is None:
        return
    assignee = {"fields": {"assignee": {"accountId": account_id}}}
    assignee_url = f"https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}"
    # response = requests.put(assignee_url, headers=HEADER, json=assignee)
    response = requests.put(assignee_url, headers=HEADER, data=json.dumps(assignee))
    try:
        data = response.json()
        print_json('ASSIGN', data)
    except Exception as e:
        pass

def __create__(issue_type, summary, description):
    # "customfield_16630": "Product Area is required."
    product_area_name = "Animation"
    product_area_id = 17785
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
        print(colored(f'https://nvidia-omniverse.atlassian.net/browse/{data["key"]}', 'cyan'))
        key = data['key']
        assign_to_me(key)


def list_issues(issues, all):
    issues_list = []
    for issue in issues:
        f = issue['fields']
        issues_list.append(
            {
                'summary': f['summary'],
                'creator': f['creator']['displayName'],
                'issue-type': f['issuetype']['name'],
                'priority': f['priority']['name'],
                # 'progress': f"{f['progress']['progress']}/{f['progress']['total']}",
                'status': f['status']['name'],
                'key': issue['key'],
                'url': f"https://nvidia-omniverse.atlassian.net/browse/{issue['key']}"
            }
        )

    lengths = dict()
    for issue in issues_list:
        for key in issue:
            if key not in lengths:
                lengths[key] = []
            lengths[key].append(len(issue[key]))

    lengths = dict([(key, max(lengths[key])) for key in lengths.keys()])

    for issue in issues_list:
        line = []
        for key in issue.keys():
            length = len(issue[key])
            line.append(f'{issue[key]}{" " * (lengths[key] - length)}')
        line = ' | '.join(line)
        line = line.rstrip(' ')

        color = get_issue_color(issue)
        if all or 'Close' not in issue['status']:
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


def __edit__(key, status, comment):
    issues = __get_my_issues__()
    # print_json('EDIT', issues)

    r = requests.get(
        f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/OM-32646/editmeta',
        headers=HEADER)
    data = r.json()

    print_json('EDIT META', data)

    data = {
    }

    if status is not None:
        transition_id = get_transition_id(key, status)
        data['transition'] = {'id': transition_id}

    if comment is not None:
        data["update"] = {
            "comment": [
                {
                    "add": {
                        # "body": {
                        "type": "doc",
                        "version": 1,
                        "content": [
                            {
                                "type": "paragraph",
                                "content": [
                                    {
                                        "text": "Bug has been fixed",
                                        "type": "text"
                                    }
                                ]
                            }
                        ]
                    }
                    # }
                }
            ]
        }

        print_json('DATA', data)

    r = requests.put(
        f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}',
        headers=HEADER,
        data=json.dumps(data))
    data = r.json()
    print_json('PUT', data)


def __delete__(key):
    issues = __get_my_issues__()
    # print_json('EDIT', issues)

    r = requests.delete(f'https://nvidia-omniverse.atlassian.net/rest/api/2/issue/{key}',
                        headers=HEADER)
    data = r.json()

    print_json('DELETE', data)


def main():
    if args.action[0] == 'create':
        __create__(args.issue_type, args.summary, args.description)
    if args.action[0] == 'edit':
        __edit__(args.key, args.status, args.comment)
    if args.action[0] == 'delete':
        __delete__(args.key)
    if args.action[0] == 'list':
        __list__(args.all)
    if args.action[0] == 'dump':
        __dump__()


main()
