#!/usr/bin/env python3

import asyncio
import os
import sys

"""
Open the last saved usda file
"""
try:
    import omni.usd

    has_usd = True

except:
    has_usd = False


def log_time():
    try:
        import omni.kit
        start_up_time = omni.kit.app.get_app().get_time_since_start_s()
        print('#' * 40)
        print(f'start up time = {start_up_time}')
        print('#' * 40)
        from datetime import datetime

        if start_up_time > 0:
            home = os.path.expanduser('~')
            dir_name = os.path.join(home, "logs", "kit")
            file_name = datetime.now().strftime(f"{dir_name}/%Y-%m-%d-%H:%M:%S.log")
            os.makedirs(dir_name, exist_ok=True)

            with open(file_name, 'w+') as fp:
                fp.write(f'{os.getenv("OSTYPE")} {start_up_time} {os.getcwd()}')

    except:
        pass


#
# mkdir -p "$dir_name"
# echo "$OSTYPE $delta_time $PWD $*" >> "$file_name"


import subprocess


async def hello_world():
    print('hello')
    await asyncio.sleep(1)
    print('world')


async def open_file_and_log(file_name):
    print('?' * 200)
    import carb
    print('1' * 200)
    success = await omni.usd.get_context().open_stage_async(file_name)
    print('2' * 200)
    while True:
        print('3' * 200)
        carb.log_warn('Trying')
        try:
            event, payload = await asyncio.wait_for(
                omni.usd.get_context().next_stage_event_async(), timeout=300.0
            )
            print(event)
            if event == int(omni.usd.StageEventType.ASSETS_LOADED):
                break
        except asyncio.TimeoutError:
            break
    log_time()


def open_file(file_name):
    omni.usd.get_context().open_stage(file_name)
    log_time()


def open_last(partial_name):
    """
    Open the last saved usda file
    :return:
    """

    root = os.getcwd()
    path = f"{root}/source/extensions"
    file = get_last_saved_file(path, partial_name)

    print(file, has_usd)
    log_time()

    if has_usd:
        open_file(file)
        return
        print('#' * 200)
        # asyncio.run(hello_world())
        asyncio.run(open_file_and_log(file))


def get_last_saved_file(path, partial_name):
    """
    Return the last saved usda file in path
    :param path: search path
    :return: last saved file
    """

    # args = f"ls -1t {path}"
    args = fr"find {path} -name {partial_name}\*.usda | xargs ls -1t"

    process = subprocess.Popen(args, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = process.communicate()
    file = out.decode().split("\n")[0]
    return file


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else ''
    open_last(part)


main()
