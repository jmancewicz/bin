#!/bin/bash

# Time the execution of a command and write it to a log if greater than 0 seconds
function log_time () {
    start_time=$(date +%s)

    "$@"

    end_time=$(date +%s)

    delta_time=$((end_time-start_time))

    if [[ "$delta_time" != "0" ]]; then
        echo "Delta $delta_time seconds"

        base="$(basename "$1")"

        dir_name="$HOME/logs/$base"
        file_name="$(date -d "- $delta_time seconds" +"$dir_name"/%Y-%m-%d-%H:%M:%S.log)"

        mkdir -p "$dir_name"
        echo "$OSTYPE $delta_time $PWD $*" >> "$file_name"
    fi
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

#"$@"
