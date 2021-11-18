import re


def read_file(file_name, index):
    with open(file_name) as fp:
        for line in fp.readlines():
            m = re.match(r'^\s*[\d.]+: \[\(.*', line)
            if m:
                print(line[:100])
                n = re.findall(r'\([^)]+\)', line)
                if index < len(n):
                    print(n[index])


def main():
    file_name = '/home/jmancewicz/dev/usd/viking/viking-bundle-flat.usda'
    index = 2068
    read_file(file_name, index)


if __name__ == '__main__':
    main()
