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

        async def wait_for_update(usd_context=omni.usd.get_context(), wait_frames=10):
            max_loops = 0
            while max_loops < wait_frames:
                _, files_loaded, total_files = usd_context.get_stage_loading_status()
                await omni.kit.app.get_app().next_update_async()
                if files_loaded or total_files:
                    continue
                max_loops = max_loops + 1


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


async def open_file_and_log(file_name):
    import carb
    await omni.usd.get_context().open_stage_async(file_name)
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
#    path = f"/work/usd"
    file = get_last_saved_file(path, partial_name)

    print('##', file)
    log_time()

    if has_usd:
        # open_file(file)
        print('#' * 200)
        asyncio.ensure_future(open_file_and_log(file))


def get_last_saved_file(path, partial_name):
    """
    Return the last saved usda file in path
    :param path: search path
    :return: last saved file
    """

#    if os.getcwd() == '/work/dev/kit-tokkio':
#        return 'omniverse://ov-content/Projects/GTC_Spring2022/Avatar/Toy_Jensen/Toy_Jensen_GTC_Spring_22/assets/char_jensenToon/rigs/ov/tj_rig_v001.usd'
#
#    if os.getcwd() == '/work/dev/animation-tools':
#        return 'omniverse://ov-content/Projects/GTC_Spring2022/Avatar/Toy_Jensen/Toy_Jensen_GTC_Spring_22/assets/char_jensenToon/rigs/ov/tj_rig_v001.usd'

    # args = f"ls -1t {path}"
    args = fr"find {path} -name {partial_name}\*.usda -or -name {partial_name}\*.usd | xargs ls -1t"

    process = subprocess.Popen(args, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = process.communicate()
    file = out.decode().split("\n")[0]
    return file


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else ''
    open_last(part)


main()
