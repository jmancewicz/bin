#!/bin/bash

# shellcheck disable=SC1090
source ~/bin/log-time.sh

# highlighting the text breaks the next/previous error in CLion
# log_build "$@" | tee build.log | sed "s,error,$(tput setaf 1)&$(tput sgr0),gi;  s,warning,$(tput setaf 3)&$(tput sgr0),gi;  s,building,$(tput setaf 2)&$(tput sgr0),gi"  | sed "s/\.\.\///g"

log_build "$@" | tee build.log | sed "s/\.\.\///g"
