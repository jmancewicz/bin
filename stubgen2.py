#!/usr/bin/python3
# -*- coding: utf-8 -*-
import os
import sys
import pathlib
import importlib
import inspect
import re
from typing import List
from mypy.stubgen import main
import glob

home = '/home/jmancewicz'

base = f'{home}/dev/Graphene/kit/_build/linux-x86_64/debug/'

sys.path.append(base)
sys.path.append(base + 'plugins')
sys.path.append(base + 'bindings-python')
sys.path.append(base + 'plugins/bindings-python')
sys.path.append(base + 'plugins/bindings-python/pxr')
sys.path.append(base + 'scripts/extensions')

# Must set LD_LIBRARY_PATH for finding .so files in linux (Set outside of this file)
paths = [
    base,
    base + 'plugins',
    base + 'bindings-python',
    base + 'plugins/bindings-python',
    base + 'plugins/bindings-python/pxr',
]

os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(paths + [os.environ.get('LD_LIBRARY_PATH', '')])

print(f'export PATH={os.pathsep.join(sys.path)}')
print(f'export LD_LIBRARY_PATH={os.environ["LD_LIBRARY_PATH"]}')


def get_modules(path):
    modules = []

    for dp, dn, fn in os.walk(path):
        for f in fn:
            if f == '__init__.py':
                m = dp.replace(path, '').strip('/').replace('/', '.')
                modules.append(m)
    return modules


root_dir = os.path.join(base, 'plugins/bindings-python')
modules = get_modules(root_dir)

excluded = ['PhysicsSchema', 'PhysicsSchemaTools', 'PhysxSchemaTools', 'PhysxSchema']
modules = [m for m in modules if m.split('.')[-1] not in excluded]
# modules = ['pxr.Gf']
# modules = ['omni.kit.ui', 'pxr.Gf']

for m in modules:
    print(m)


class ClassDesc:
    def __init__(self, text='', name=''):
        self.text = f'{text}\n\n' if len(text) > 0 else ''
        self.name = name
        self.base = ''
        self.children = []

        m = re.match('class (\w+)\(([\.\w]+)\)', self.text.strip('\n'))
        if m:
            self.name = m.group(1)
            self.base = m.group(2)


def get_sig_from_doc(member):
    doc = inspect.getdoc(member[1])
    if doc is None:
        return doc

    sigs = []
    for line in doc.split('\n'):
        m = re.match(f'{member[0]}\(.*\).*', line)
        if m:
            sigs.append(line.strip())

    if len(sigs) < 1:
        return None

    if len(sigs) > 1:
        print('#' * 40)
        print(doc)
        print(sigs)
        if len(sigs) > 10:
            exit(0)
        ol = ['@overload'] * len(sigs)
        sigs = [val for pair in zip(ol, sigs) for val in pair]
        print(sigs)

    return sigs


class Module:
    def __init__(self, name):
        self.name = name
        self.text = ''
        self.imports = set()

    def _print(self, line, indent=0):
        i = "    " * indent

        self.text += f'{i}{line}\n'
        # print(f'{i}{line}')

    def _raise(self, type_name, member):
        print(f'{type_name}{member}')
        raise Exception('not handled')

    def _class(self, member, indent=0):
        mro = inspect.getmro(member[1])
        base_class = 'object'
        for m in mro[1:]:
            if m.__name__ == 'pybind11_object':
                continue
            if m.__module__ not in [mro[0].__module__, 'builtins']:
                base_class = '.'.join([m.__module__, m.__name__])
                self.imports.add(m.__module__)
            else:
                base_class = m.__name__
            break

        self._print(f'\n', 0)
        self._print(f'class {member[0]}({str(base_class)}):', indent)

    def _function(self, cls, member, indent=0):
        try:
            sig = inspect.signature(member[1])
            ret = sig.return_annotation
            ret = None if ret is inspect._empty else ret
        except ValueError:
            sigs = get_sig_from_doc(member)
            if sigs is not None:
                print('SIG', sigs)
                for sig in sigs:
                    self._print(f'def {sig}', indent)
                return
            args = ['*args', '**kwargs']
            if cls is not None:
                args = ['self'] + args
            sig = f'({", ".join(args)})'
            ret = 'Any'
        self._print(f'def {member[0]}{str(sig)} -> {str(ret)}: ...', indent)

    def _method(self, cls, member, indent=0):
        # is this method defined in this class or inherited?
        if member[0] not in cls.__dict__.keys():
            return
        return self._function(cls, member, indent)

    def _routine(self, cls, member, indent=0):
        return self._function(cls, member, indent)

    def _datadescriptor(self, cls, member, indent=0):
        if member[0] not in cls.__dict__.keys():
            return
        name = member[0]
        self._print(f'@property', indent)
        self._print(f'def {name}(self) -> Any: ...', indent)
        self._print(f'@{name}.setter', indent)
        self._print(f'def {name}(self, val: Any) -> None: ...', indent)

    def _sort_classes(self):
        root = ClassDesc(name='root')
        objects = ClassDesc(name='object')
        classes = [objects]
        other = []
        blocks = re.split(r'^\b|\n+\b', self.text)
        for block in blocks:
            # block = block.strip('\n')
            if block.startswith('class '):
                classes.append(ClassDesc(text=block))
            else:
                if len(block) > 0:
                    other.append(block)

        for cls in classes:
            base_class = next((x for x in classes if cls.base == x.name), root)
            base_class.children.append(cls)

        for cls in classes:
            cls.children.reverse()

        text = '\n\n' + '\n'.join(other) + '\n\n'

        nodes = [root]
        while len(nodes) > 0:
            node = nodes.pop()
            text += node.text
            nodes += node.children

        self.text = text


class StubGen:
    def __init__(self, module_name, root_dir, stubs_dir):
        self.module_name = module_name
        self.root_dir = root_dir
        self.stubs_dir = stubs_dir
        self.init_text = ''
        self.modules: List[Module] = []
        self.done = set()

    def _write_modules(self):
        for module in self.modules:
            if module.name.startswith('_'):
                self.init_text += f'from .{module.name} import *\n'
                self.write_module(module)

    def recurse(self, cls, member, module=None, indent=0):
        key = f'{cls} {member} {module}'
        if key in self.done:
            print(f'{key} is done!')
        self.done.add(key)

        if member[0].startswith('__'):  # and member[0] is not '__init__':
            return

        recurse = False
        if inspect.ismodule(member[1]):
            if not hasattr(member[1], '__file__') or not member[1].__file__.startswith(
                    self.root_dir):
                return

            module = Module(member[0])
            print(f'# Module {module.name}')
            self.modules.append(module)
            indent = -1
            recurse = True
        elif inspect.isclass(member[1]):
            module._class(member, indent)
            cls = member[1]
            recurse = True
        elif inspect.isfunction(member[1]):
            module._function(cls, member, indent)
        elif inspect.ismethod(member[1]):
            module._method(cls, member, indent)
        elif inspect.isroutine(member[1]):
            module._routine(cls, member, indent)
        elif inspect.isdatadescriptor(member[1]):
            module._datadescriptor(cls, member, indent)
        else:
            # if inspect.ismodule(member[1]):
            #     self._raise('module', member)
            # if inspect.isclass(member[1]):
            #     self._raise('class', member)
            # if inspect.ismethod(member[1]):
            #     self._raise('method', member)
            # if inspect.isfunction(member[1]):
            #     self._raise('function', member)
            if inspect.isgeneratorfunction(member[1]):
                self._raise('generatorfunction', member)
            if inspect.isgenerator(member[1]):
                self._raise('generator', member)
            if inspect.istraceback(member[1]):
                self._raise('traceback', member)
            if inspect.isframe(member[1]):
                self._raise('frame', member)
            if inspect.iscode(member[1]):
                self._raise('code', member)
            if inspect.isbuiltin(member[1]):
                self._raise('builtin', member)
            # if inspect.isroutine(member[1]):
            #     self._raise('routine', member)
            if inspect.isabstract(member[1]):
                self._raise('abstract', member)
            if inspect.ismethoddescriptor(member[1]):
                self._raise('methoddescriptor', member)
            if inspect.isdatadescriptor(member[1]):
                self._raise('datadescriptor', member)
            if inspect.isgetsetdescriptor(member[1]):
                self._raise('getsetdescriptor', member)
            if inspect.ismemberdescriptor(member[1]):
                self._raise('memberdescriptor', member)

        if recurse:
            members = inspect.getmembers(member[1])
            for mem in members:
                self.recurse(cls, mem, module, indent + 1)

    def _mkdir(self):
        pyi_dir = self.module_name.replace('.', os.path.sep)
        pyi_dir = os.path.join(self.stubs_dir, pyi_dir)
        pathlib.Path(pyi_dir).mkdir(parents=True, exist_ok=True)
        return pyi_dir

    def write_init(self):
        pyi_dir = self._mkdir()
        pyi_file_name = os.path.join(pyi_dir, '__init__.pyi')

        print(f'Write Init {self.module_name} => {pyi_file_name}')
        with open(pyi_file_name, 'w') as pyi_file:
            pyi_file.write(self.init_text)

    def write_module(self, module):
        pyi_dir = self._mkdir()
        pyi_file_name = os.path.join(pyi_dir, f'{module.name}.pyi')

        module._sort_classes()

        print(f'Write {module.name} => {pyi_file_name}; ({len(module.text)})')
        with open(pyi_file_name, 'w') as pyi_file:
            pyi_file.write('from typing import Any, List, overload\n\n')
            for imp in module.imports:
                pyi_file.write(f'import {imp}\n')
            pyi_file.write(module.text)

    def doit(self):
        try:
            mod = importlib.import_module(self.module_name)
            if self.module_name.startswith('pxr.'):
                name = self.module_name.split('.')[-1]
                name = f'_{name[0].lower()}{name[1:]}'
                self.recurse(None, [name, mod])
            else:
                self.recurse(None, [self.module_name, mod])

            self._write_modules()
            self.write_init()
        except ImportError as e:
            print(e)


output_dir = 'stubs'
if __name__ == '__main__':

    sys.argv[0] = re.sub(r'(-script\.pyw?|\.exe)?$', '', sys.argv[0])

    use_new = True
    for module in modules:
        if use_new:
            stubgen = StubGen(module, root_dir, output_dir)
            stubgen.doit()
        else:
            # pxr.Trace tries to import __main__ and fails when processed as a package, so only treat it as a module.
            type_arg = '-m' if module.startswith('pxr.') else '-p'

            sys.argv = [sys.argv[0], type_arg, module, '--output', output_dir]
            print(sys.argv)
            try:
                main()
            except Exception as e:
                print('Error', e)
            continue
            if module.startswith('pxr.'):
                path_list = [output_dir] + module.split('.')
                dir_name = os.path.join(*path_list)
                files = glob.glob(os.path.join(dir_name, '_[a-zA-Z]*.pyi'))
                init = os.path.join(dir_name, '__init__.pyi')
                if os.path.exists(init):
                    with open(init, 'a') as f:
                        for file_name in files:
                            file_name = os.path.split(file_name)
                            file_name = file_name[-1].replace('.pyi', '')
                            f.write('from .%s import *\n' % file_name)
