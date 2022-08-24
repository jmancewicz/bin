_jira_complete()
{
    local cur prev opts node_names
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    opts=`$HOME/bin/jira --help | grep -Po ' --[\w-]+' | awk '{print $1}'`
    commands=`$HOME/bin/jira --help | grep -A1 'positional arguments:' | tail -1 | sed 's/[{},]/ /g'`

    if [[ ${cur} == -* ]] ; then
        COMPREPLY=( $(compgen -W "${opts}" -- ${cur}) )
        return 0
    fi

    COMPREPLY=( $(compgen -W "${commands}" -- ${cur}) )
}

complete -F _jira_complete jira
