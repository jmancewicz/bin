#!/bin/bash

# Time the execution of a command and write it to a log if greater than 0 seconds
function log_time () {
    start_date=$(date)
    start_time=$(date +%s)

    "$@"
    status=$?

    end_time=$(date +%s)

    delta_time=$((end_time-start_time))

    echo "$start_date"
    date

    if [[ "$delta_time" != "0" ]]; then
        echo "Delta $delta_time seconds"

        base="$(basename "$1")"

        dir_name="$HOME/logs/$base"
        file_name="$(date -d "- $delta_time seconds" +"$dir_name"/%Y-%m-%d-%H:%M:%S.log)"

        mkdir -p "$dir_name"
        echo "$OSTYPE $delta_time $PWD $*" >> "$file_name"
    fi
    return $status
}

function get_waiting_file () {
    dir_name="$HOME/logs/waiting/"
    file="$(grep -Pl '^\S+ \d+:\d+- ' "$dir_name"*.log | sort | tail -1)"
    echo "$file"
}

function wait () {
    waiting_file="$(get_waiting_file)"
    if [ -n "$waiting_file" ];
    then
        echo "$waiting_file is already waiting. unwait to close it."
        head "$waiting_file"
        return
    fi

    dir_name="$HOME/logs/waiting/"
    file_name="$(date +"$dir_name"/%Y-%m-%d-%H:%M:%S.log)"
    start_time="$(date +%H:%M)"
    mkdir -p "$dir_name"
    echo "$OSTYPE $start_time- $PWD $*" >> "$file_name"
}

function unwait () {
    waiting_file="$(get_waiting_file)"
    if [ -z "$waiting_file" ];
    then
        dir_name="$HOME/logs/waiting/"
        echo "There are no open log files in $dir_name. wait before you unwait."
        return
    fi

    end_time="$(date +%H:%M)"
    sed -i "s/[0-9]-/&$end_time/" "$waiting_file"
    head "$waiting_file"
}

function __log_code_changes() {
    n_minutes=15
    n_seconds=$((n_minutes * 60))
    # check these dirs for changes
    for dir in ~/bin /work/dev/animation-tools* /work/dev/particle-system* /work/dev/kit-*
    do
      # shellcheck disable=SC2164
      cd "$dir"
      files=$(~/bin/git-ls-recently-modified-files)

      if [ -n "$files" ];
      then
        dir_name="$HOME/logs/coding/"
        file_name="$(date -d "- $n_minutes minutes" +"$dir_name"/%Y-%m-%d-%H:%M:%S.log)"
        start_time="$(date +%H:%M)"
        mkdir -p "$dir_name"
        echo "$OSTYPE $n_seconds $dir" >> "$file_name"
        echo "$OSTYPE $n_seconds $dir" "$file_name"

        return
      fi
    done
}

# */15  * * * * (source ~/bin/log-time.sh ; log_code_changes)

function log_code_changes() {
  # Run in a subshell so the dir does not change
  (__log_code_changes)
}

function log_build() {
  # Run in a subshell so the dir does not change
    echo "$@"

    # set BUILD_NUMBER to disable -it in linbuild.sh
    # export BUILD_NUMBER="2112.0 set BUILD_NUMBER to disable -it in linbuild.sh"
    export BUILD_NUMBER="2112"

    log_time "$@"

    status=$?
    if [ "$status" -eq "0" ]; then
        echo PASS
        paplay /usr/share/sounds/ubuntu/stereo/dialog-information.ogg
    else
        echo FAIL
        paplay /usr/share/sounds/ubuntu/stereo/dialog-error.ogg
    fi
    return $status
}

#"$@"
