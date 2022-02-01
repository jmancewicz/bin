#!/bin/bash

# Time the execution of a command and write it to a log if greater than 0 seconds

start_time=$(date +%s)

"$@"

end_time=$(date +%s)

delta_time=$((end_time-start_time))

if [[ "$delta_time" != "0" ]]; then
    echo "Delta $delta_time seconds"

    base="$(basename "$1")"

    dir_name="$HOME/logs/$base"
    file_name="$(date +"$dir_name"/%Y-%m-%d-%H:%M:%S.log)"

    mkdir -p "$dir_name"
    echo "$OSTYPE $delta_time $PWD $*" >> "$file_name"
fi
