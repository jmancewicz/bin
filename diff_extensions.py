import os
import subprocess

def diff_extensions(a, b):
    base = '/home/jmancewicz/dev/animation-tools/source/extensions'
    for root, dirs, files in os.walk(os.path.join(base, a)):
        for file in files:
            a_path = os.path.join(root, file)
            if '__pycache__' in a_path:
                continue
            b_path = a_path.replace(a, b)
            if os.path.exists(b_path):
                print(a_path, b_path)

                out = get_output(['diff', a_path, b_path])
                if len(out) > 0:
                    out = get_output(['meld', a_path, b_path])
                    print(out)


def get_output(cmd):
    process = subprocess.Popen(cmd,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    out, err = process.communicate()
    return out.decode()


diff_extensions('omni.anim.deltaMush', 'omni.anim.prox')
