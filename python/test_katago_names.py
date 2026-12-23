"""Every name that a file under python/ takes from a katago.* module must exist in that module.

An upstream merge can delete a function that only a fork file still calls. Git sees no conflict, and CI does not run
the tests that need torch, so nothing fails. This reads the sources with ast and imports none of them, so it needs
neither torch nor numpy.

Checked: `from katago.a import name`, and `module.name` where module was imported from katago in the same file
(`import katago.a`, `import katago.a as m`, `from katago import a`, and the relative forms).

Not checked, and never reported as missing:
- names from a module that uses `import *`, `sys.modules`, `globals`, `exec` or a module-level `__getattr__`
- a local name that the same file also binds to something else (a parameter, a variable, another import)
- a module reached through another variable (`m = modelconfigs`), getattr, or a string such as a mock.patch target
- a name that some file assigns onto the module (`module.name = ...`)
- imports in the body or a handler of a `try` that has an `except`, and later uses of a module missing there

A name that another file adds with `setattr(module, "name", ...)` is not seen either, and would be reported.
A name bound only under a module-level `if`, `try` or loop counts as existing. Attributes of classes and objects,
call arguments, and modules outside katago (muon, the scripts in python/) are out of scope.
"""
import ast
import tempfile
import types
import unittest
from pathlib import Path

PYTHON = Path(__file__).resolve().parent
MODULE_ATTRIBUTES = set(dir(types.ModuleType("m"))) | {"__file__", "__path__"}
DYNAMIC = (["globals"], ["exec"], ["sys", "modules"])
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def bound_names(node):
    """The names that this one node binds, imports excluded."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler)):
        return [node.name] if node.name else []
    if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
        return [node.id]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, (ast.MatchAs, ast.MatchStar)):
        return [node.name] if node.name else []
    return []


def imported_names(node):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [alias.asname or alias.name.split(".")[0] for alias in node.names]
    return []


def module_names(tree):
    """The names a module defines, or None when they cannot be known from its source."""
    names, pending = set(), list(tree.body)
    while pending:
        node = pending.pop()
        names.update(bound_names(node) + imported_names(node))
        if not isinstance(node, SCOPES):
            pending.extend(ast.iter_child_nodes(node))
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            names.update(node.names)
        if (isinstance(node, (ast.Name, ast.Attribute)) and dotted(node) in DYNAMIC
                or isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)):
            return None
    return None if "__getattr__" in names else names


def dotted(node):
    """['a', 'b', 'c'] for the expression a.b.c, or None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return [node.id, *reversed(parts)] if isinstance(node, ast.Name) else None


def import_source(node, package):
    """The absolute module that a `from ... import` reads. package is the importing file's package, as a list."""
    if not node.level:
        return node.module
    return ".".join(package[:len(package) - node.level + 1] + ([node.module] if node.module else []))


def is_katago(name):
    return name.split(".")[0] == "katago"


def check(python):
    """(number of names checked, sorted 'file:line module.name' for each missing one) for a python/ directory."""
    trees = {path.relative_to(python): ast.parse(path.read_text(encoding="utf-8"), str(path))
             for path in sorted(python.rglob("*.py"))}
    modules = {}
    for path, tree in trees.items():
        if path.parts[0] == "katago":
            parts = path.with_suffix("").parts
            modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = module_names(tree)
    for name in list(modules):
        parent, _, child = name.rpartition(".")
        if modules.get(parent) is not None:
            modules[parent].add(child)

    uses, assigned = [], set()  # (file, line, module, name); (module, name)
    for path, tree in trees.items():
        package = list(path.parent.parts)
        guarded = {id(inner) for node in ast.walk(tree) if isinstance(node, ast.Try) and node.handlers
                   for statement in [*node.body, *node.handlers] for inner in ast.walk(statement)}
        optional = set()  # missing modules, and their missing parents, that a guarded import names
        meanings = {}  # local name -> what the file binds it to: katago modules, or None for anything else
        for node in ast.walk(tree):
            for name in bound_names(node):
                meanings.setdefault(name, set()).add(None)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = alias.name if alias.asname else alias.name.split(".")[0]
                    meanings.setdefault(alias.asname or target, set()).add(target if is_katago(target) else None)
                    if is_katago(alias.name) and alias.name not in modules:
                        if id(node) in guarded:
                            parts = alias.name.split(".")
                            optional.update(".".join(parts[:i + 1]) for i in range(len(parts)))
                        else:
                            uses.append((path, node.lineno, *alias.name.rpartition(".")[::2]))
            elif isinstance(node, ast.ImportFrom):
                source = import_source(node, package) or ""
                for alias in node.names:
                    target = f"{source}.{alias.name}"
                    meanings.setdefault(alias.asname or alias.name, set()).add(target if target in modules else None)
                    if is_katago(source) and alias.name != "*" and id(node) not in guarded:
                        uses.append((path, node.lineno, source, alias.name))
        for node in ast.walk(tree):
            chain = dotted(node) if isinstance(node, ast.Attribute) else None
            found = meanings.get(chain[0], set()) if chain else set()
            if len(found) != 1 or None in found:
                continue
            module = ".".join([*found, *chain[1:-1]])
            if f"{module}.{chain[-1]}" in optional:
                continue
            if module in modules and isinstance(node.ctx, ast.Load):
                uses.append((path, node.lineno, module, chain[-1]))
            elif module in modules:
                assigned.add((module, chain[-1]))

    checked, missing = 0, []
    for path, line, module, name in uses:
        names = modules.get(module, set())  # a module that does not exist has no names
        if names is None or (module, name) in assigned:
            continue
        checked += 1
        if name not in names | MODULE_ATTRIBUTES:
            missing.append(f"python/{path.as_posix()}:{line} {module}.{name}")
    return checked, sorted(missing)


class KatagoNamesTest(unittest.TestCase):
    def test_every_name_used_from_katago_exists(self):
        checked, missing = check(PYTHON)
        print(f"{checked} names checked, {len(missing)} missing", flush=True)
        self.assertGreater(checked, 0, "nothing was checked")
        self.assertEqual(missing, [])

    def check_files(self, files):
        with tempfile.TemporaryDirectory() as folder:
            for name, text in files.items():
                path = Path(folder, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            return check(Path(folder))

    def test_missing_names_are_found_in_every_import_form(self):
        module = {"katago/__init__.py": "", "katago/a.py": "def here(): pass\nif here:\n    maybe = 1\n"}
        for text in ("from katago.a import {}", "from katago import a\na.{}", "import katago.a\nkatago.a.{}",
                     "import katago.a as m\ndef f():\n    return m.{}()"):
            with self.subTest(text=text):
                for name in ("here", "maybe"):
                    self.assertEqual(self.check_files({**module, "use.py": text.format(name)})[1], [])
                _, missing = self.check_files({**module, "use.py": text.format("gone")})
                self.assertEqual([entry.split()[1] for entry in missing], ["katago.a.gone"])
        _, missing = self.check_files({**module, "katago/b.py": "from . import a\na.gone"})
        self.assertEqual(missing, ["python/katago/b.py:2 katago.a.gone"])
        guarded = "try:\n    import katago.a\nexcept ImportError:\n    pass\nkatago.a.gone"
        _, missing = self.check_files({**module, "use.py": guarded})
        self.assertEqual(missing, ["python/use.py:5 katago.a.gone"])
        _, missing = self.check_files({**module, "use.py": "import katago.old"})
        self.assertEqual(missing, ["python/use.py:1 katago.old"])

    def test_undecidable_names_are_not_reported(self):
        plain = "def here(): pass\n"
        for source, use in (
            ("from os.path import *", "from katago.a import gone"),
            ("import sys\nsetattr(sys.modules[__name__], 'gone', 1)", "from katago.a import gone"),
            ("def __getattr__(name): return 1", "from katago.a import gone"),
            (plain, "from katago import a\ndef f(a):\n    return a.gone"),
            (plain, "from katago import a\na.gone = 1\na.gone"),
            (plain, "try:\n    from katago.a import gone\nexcept ImportError:\n    gone = None"),
            (plain, "try:\n    import katago.old\nexcept ImportError:\n    pass\nelse:\n    katago.old.run()"),
            (plain, "try:\n    import katago.old.b\nexcept ImportError:\n    pass\nelse:\n    katago.old.b.run()"),
            (plain, "try:\n    import katago.a as m\nexcept ImportError:\n    import katago.old as m"),
        ):
            with self.subTest(source=source, use=use):
                files = {"katago/__init__.py": "", "katago/a.py": source, "use.py": use}
                self.assertEqual(self.check_files(files)[1], [])


if __name__ == "__main__":
    unittest.main()
