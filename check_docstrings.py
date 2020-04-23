import os
import re

def error(file, line_num, error, line):
    print('%s:%s %s\t    %s' % (os.path.realpath(file), line_num + 1, error, line))

def check_def_docstring(file, start_line_num, lines, args, function_name):
    if len(args) > 0 and args[0] == 'self':
        args = args[1:]

    base_indent = ''
    in_args = False
    in_return = False
    arg_docs = dict()
    arg = ''
    arg_list = []
    num_blanks = 0
    for i, line in enumerate(lines):
        line_num = start_line_num + i + 1

        # Check tht the first line is capitalized.
        if i == 0 and not re.match('[A-Z]', line.strip()):
            error(file, line_num , 'Missing capital.', line)

        if line.strip() == 'Returns:':
            in_args = False
            in_return = True

        if in_args:
            m = re.match('^(\s*)', line)
            indent = len(m.group(1))
            m = re.match('^(\s*)(\w+) \(.*\):', line) or re.match('^(\s*)(\w+):', line)
            if indent == base_indent + 4:
                if m:
                    arg = m.group(2)
                    arg_list += [arg]
                    arg_docs[arg] = [line]
                else:
                    error(file, line_num, 'Bad indent.', line)

                m = re.match('^\s*\w+ \(.*\):', line)
                if not m:
                    error(file, line_num, 'Missing type.', line)

                m = re.match('^.*:\s+\w+', line)
                if not m:
                    error(file, line_num, 'Missing description.', line)


            elif indent == base_indent + 8:
                arg_docs[arg] += [line]
            elif indent == 0:
                num_blanks += 1
                if num_blanks > 1:
                    error(file, line_num, 'Too many blank lines in args.', line)
            else:
                error(file, line_num, 'Bad indent spacing.', line)

        m = re.match('^(\s*)Args:', line)
        if m:
            base_indent = len(m.group(1))
            in_args = True

    # Check that the args are documented
    A = set(args)
    B = set(arg_list)
    for arg in A.difference(B):
        error(file, start_line_num, 'Missing doc for %s.' % arg, arg)
    for arg in B.difference(A):
        error(file, start_line_num, 'Doc found for missing arg %s.' % arg, arg)

    if function_name != '__init__' and not in_return and len(lines) > 1:
        error(file, start_line_num, 'No Returns.', '')

def check_class_docstring(file, start_line_num, lines):
    return
    # for i, line in enumerate(lines):
    #     line_num = start_line_num + i + 1
    #     error(file, line_num , 'Something', line)

def check(file):
    with open(file) as fp:
        prev_line = ''
        in_class_docstring = False
        in_def_docstring = False
        start_line_num = 0
        function_name = ''
        docstring = ['123']
        args = []
        for line_num, line in enumerate(fp):
            line = line.strip('\n')

            # check for one liners
            # like    """Class to convert class tensor to an image."""
            m = re.match('^([ ]*)"""(.*)""".*', line)
            if m:
                text = m.group(2)
                # Check for leading capital letter.
                if not re.match('^[A-Z].*', text):
                    error(file, line_num, 'Missing capital.', line)
                # Check for trailing period.
                if not re.match('^.*\.', text):
                    error(file, line_num, 'Missing period.', line)

            # Check for class doc string
            if prev_line.strip().startswith('class ') and not line.strip().startswith('"""'):
                error(file, line_num, 'Missing class docstring.', line)

            # Check for def doc string
            if prev_line.strip().startswith('def ') and not line.strip().startswith('"""'):
                error(file, line_num, 'Missing def docstring.', line)


            # Check that there are not trailing whitespaces.
            if line.endswith(' '):
                error(file, line_num, 'Trailing white spaces.', line)

            # Check for block docstrings
            m = re.match('^([ ]*)"""', line)
            if m:
                if in_def_docstring:
                    check_def_docstring(file, start_line_num, docstring, args, function_name)
                    in_def_docstring = False

                if in_class_docstring:
                    check_class_docstring(file, start_line_num, docstring)
                    in_class_docstring = False

                if not in_def_docstring and prev_line.strip().startswith('def '):
                    # Get the args
                    m = re.search('(\w+)\((.*)\)', prev_line)
                    if m:
                        function_name = m.group(1)
                        args = [re.sub('=.*', '', a.strip())
                                for a in m.group(2).split(',') if len(a) > 0]
                    else:
                        function_name = 'unknown'
                        args = []
                    # Check if it is a one liner
                    m = re.match('^[ ]*"""(.*)""".*', line)
                    if m:
                        check_def_docstring(file, line_num - 1, [m.group(1)], args, function_name)
                    else:
                        in_def_docstring = True
                        docstring = []
                        start_line_num = line_num

                if not in_class_docstring and prev_line.strip().startswith('class '):
                    # Check if it is a one liner
                    m = re.match('^([ ]*)"""(.*)""".*', line)
                    if m:
                        check_class_docstring(file, line_num - 1, [m.group(1)])
                    else:
                        in_class_docstring = True
                        docstring = []
                        start_line_num = line_num

            else:
                if in_def_docstring or in_class_docstring:
                    docstring += [line]

            prev_line = line


if __name__ == '__main__':
    for root, dirs, files in os.walk('.'):
        for file in files:
            if file.endswith(".py"):
                check(os.path.join(root, file))
