#!/usr/bin/env python3

import argparse
import json
import subprocess
import sys
from termcolor import colored
import requests

API_TOKEN = 'wesKnLHOkbSkqOoIxYVrCB77'
EMAIL = 'jmancewicz@nvidia.com'

command = f'echo -n {EMAIL}:{API_TOKEN} | base64'
ret = subprocess.run(command, stdout=subprocess.PIPE, shell=True)
AUTH = ret.stdout.strip(b'\n')
AUTH = AUTH.decode("utf-8")

HEADER = {'Authorization': f'Basic {AUTH}', 'Content-Type': 'application/json'}

PROJECT_KEY = "OM"


def get_issue_types():
    r = requests.get('https://nvidia-omniverse.atlassian.net/rest/api/2/issue/createmeta',
                     headers=HEADER)
    data = r.json()
    for project in data['projects']:
        if project['key'] == PROJECT_KEY:
            return [issue_type['name'] for issue_type in project['issuetypes']]

    return None


IN_CREATE = sys.argv[1] == 'create'
IN_EDIT = sys.argv[1] == 'edit'

parser = argparse.ArgumentParser(description='interface with jira')
ACTION_CHOICES = ['create', 'list', 'show', 'edit', 'dump']
parser.add_argument('action', type=str, nargs=1, help='ogn files', choices=ACTION_CHOICES)

ISSUE_TYPES = get_issue_types()
parser.add_argument('-i', '--issue-type', type=str, nargs='?', choices=ISSUE_TYPES,
                    required=IN_CREATE)

parser.add_argument('-k', '--key', type=str, nargs='?', required=IN_EDIT)
parser.add_argument('-t', '--status', type=str, nargs='?')
parser.add_argument('-m', '--comment', type=str, nargs='?')
parser.add_argument('-s', '--summary', type=str, nargs='?', required=IN_CREATE)
parser.add_argument('-d', '--description', type=str, nargs='?', required=IN_CREATE)
args = parser.parse_args()


def __get_my_issues__():
    r = requests.get(
        f'https://nvidia-omniverse.atlassian.net/rest/api/2/search?jql=assignee=currentuser()',
        headers=HEADER)
    data = r.json()
    return data['issues']


def __create__(issue_type, summary, description):
    data = {
        "fields": {
            "project": {
                "key": PROJECT_KEY
            },
            "summary": summary,
            "description": description,
            "issuetype": {
                "name": issue_type
            }
        }
    }

    print(data)
    # r = requests.post('https://nvidia-omniverse.atlassian.net/rest/api/2/issue/',
    #                   data=data,
    #                   headers=HEADER)
    # data = r.json()


def list_issues(issues):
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


def __list__():
    issues = __get_my_issues__()
    list_issues(issues)


def __dump__():
    issues = __get_my_issues__()
    print(json.dumps(issues, indent=4, sort_keys=True))


def __edit__(key, status, comment):
    issues = __get_my_issues__()
    print(json.dumps(issues, indent=4, sort_keys=True))


def main():
    pass
    if args.action[0] == 'create':
        __create__(args.issue_type, args.summary, args.description)
    if args.action[0] == 'edit':
        __edit__(args.key, args.status, args.comment)
    if args.action[0] == 'list':
        __list__()
    if args.action[0] == 'dump':
        __dump__()


main()
