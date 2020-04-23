#!/usr/bin/python

import commands
cur_pos = ' '.join(commands.getoutput('xdotool getmouselocation').replace(':', ' ').split(' ')[1:4:2])
web_pos = '3000 500'

commands.getoutput('xdotool mousemove %s' % web_pos)
commands.getoutput('xdotool click')
commands.getoutput('xdotool key --clearmodifiers ctrl+r')
commands.getoutput('xdotool sleep 1')
commands.getoutput('xdotool key --clearmodifiers Return')
commands.getoutput('xdotool mousemove %s' % cur_pos)

print cur_pos

