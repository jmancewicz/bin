#!/bin/bash

# shellcheck disable=SC1090
source ~/bin/log-time.sh

log_build "$@" | sed "s,error,$(tput setaf 1)&$(tput sgr0),gi;  s,warning,$(tput setaf 3)&$(tput sgr0),gi;  s,building,$(tput setaf 2)&$(tput sgr0),gi"
