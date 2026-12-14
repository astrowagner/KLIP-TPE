"""Check the package's documentation rule on every module brought up to it.

The rule is Kevin Wagner's of 2026-11-12, modeled on VIP's docstrings after Vivek Vijayakumar's
review.  Every function, method, class and script gets a numpydoc docstring, clear and direct for
a researcher who knows the field but not the code.  It opens with a one-line summary.  The
field's terms (PSF, FWHM, lambda/D, ADI, RDI, KL modes, field rotation) stand without a
definition, and every variable that is not a parameter is defined.  Each parameter, field,
option and output gets an entry whose type line carries the type, the shape and the default,
then one sentence with units, and a second or third only where a reader needs it.  The code's
history, such as the IDL predecessor it succeeds, goes under Notes.

What this test checks, on each module in ``DONE``:

* Every function, method and class has a docstring.  Functions nested inside other functions
  are local helpers and are left out.
* A function's docstring has a numpydoc ``Parameters`` section with an entry for each of its
  parameters (``self`` and ``cls`` aside), and each entry has 1 to 3 sentences.  A class's
  ``__init__`` may leave its parameters to the class docstring.
* A function that returns a value has a ``Returns`` section, a generator a ``Yields`` section,
  with 1 to 3 sentences per entry.  A property only needs its summary.
* A function that writes a file has a ``Returns`` (or ``Yields``) section too, since the rule counts
  the files a function writes among its outputs, with the state it changes (2026-11-30).  The check
  sees a file written in the function's own body (:func:`_writes_file`).
* A function that changes state names each piece in a ``Returns`` (or ``Yields``) entry, of 1 to 3
  sentences (2026-12-02).  The check sees what the function's own body changes
  (:func:`_changed_state`): an attribute of its instance, a module-level variable, or a parameter
  changed in place, through an assignment, a ``del`` or a call of :data:`_MUTATORS`.  What a function
  changes through the functions it calls is left to the reader.
* A dataclass documents every field in an ``Attributes`` (or ``Parameters``) section.

``python tests/test_docstrings.py klip_tpe/MODULE.py`` lists what a module still lacks.
"""
from __future__ import annotations

import ast
import os
import re
import sys
from typing import Dict, Iterable, List, Optional, Tuple

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: the modules brought up to the rule, checked here.  The list grows module by module.
DONE = [
    "klip_tpe/animate.py",
    "klip_tpe/backends/custom.py",
    "klip_tpe/backends/pyklip.py",
    "klip_tpe/backends/spaceklip.py",
    "klip_tpe/backends/vip.py",
    "klip_tpe/bench.py",
    "klip_tpe/candidates.py",
    "klip_tpe/chainfit.py",
    "klip_tpe/cli.py",
    "klip_tpe/companion.py",
    "klip_tpe/contrast_grid.py",
    "klip_tpe/datasets.py",
    "klip_tpe/durable.py",
    "klip_tpe/extract.py",
    "klip_tpe/extract_display.py",
    "klip_tpe/final_display.py",
    "klip_tpe/final_grid.py",
    "klip_tpe/fmmf.py",
    "klip_tpe/heartbeat.py",
    "klip_tpe/idl_replay.py",
    "klip_tpe/injection.py",
    "klip_tpe/instruments/ales.py",
    "klip_tpe/instruments/generic.py",
    "klip_tpe/instruments/miri.py",
    "klip_tpe/instruments/near.py",
    "klip_tpe/instruments/nomic.py",
    "klip_tpe/instruments/search_space.py",
    "klip_tpe/klip.py",
    "klip_tpe/klip_gpu.py",
    "klip_tpe/metrics.py",
    "klip_tpe/optimizers.py",
    "klip_tpe/panels.py",
    "klip_tpe/parallel.py",
    "klip_tpe/param_verify.py",
    "klip_tpe/plots.py",
    "klip_tpe/positions.py",
    "klip_tpe/products.py",
    "klip_tpe/profiling.py",
    "klip_tpe/reducer.py",
    "klip_tpe/refine.py",
    "klip_tpe/reflib.py",
    "klip_tpe/rescale.py",
    "klip_tpe/space.py",
    "klip_tpe/stitch.py",
    "klip_tpe/stpsf_psf.py",
    "klip_tpe/synthetic.py",
    "klip_tpe/verify.py",
    "klip_tpe/version.py",
    "klip_tpe/viewer.py",
    "tests/test_docstrings.py",
    "tests/test_klip_annular_doc.py",
]

_SECTION = re.compile(r"^\s*-{3,}\s*$")


def sections(doc: str) -> Dict[str, List[str]]:
    """Split a numpydoc docstring into its sections.

    Parameters
    ----------
    doc : str
        Docstring, already cleaned of its common indentation (``ast.get_docstring``).

    Returns
    -------
    out : dict of str to list of str
        Lines under each section title, such as ``"Parameters"``, the dashes left out.  Text
        before the first section is under ``""``.
    """
    out: Dict[str, List[str]] = {"": []}
    cur = ""
    lines = doc.splitlines()
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and lines[i].strip() and _SECTION.match(lines[i + 1]):
            cur = lines[i].strip()
            out[cur] = []
            i += 2
            continue
        out[cur].append(lines[i])
        i += 1
    return out


def entries(lines: List[str]) -> Dict[str, str]:
    """Read the entries of a numpydoc section, each name with its description.

    Parameters
    ----------
    lines : list of str
        Lines of the section, as :func:`sections` gives them.

    Returns
    -------
    out : dict of str to str
        Description of each entry, its lines joined by spaces.  ``a, b : float`` gives entries
        ``a`` and ``b``, and ``*args`` gives ``args``.
    """
    body = [ln for ln in lines]
    ind = min((len(ln) - len(ln.lstrip()) for ln in body if ln.strip()), default=0)
    out: Dict[str, str] = {}
    names: List[str] = []
    for ln in body:
        if not ln.strip():
            continue
        lead = len(ln) - len(ln.lstrip())
        if lead == ind:
            head = ln.strip().split(" : ", 1)[0].strip()
            names = [n.strip().lstrip("*") for n in head.split(",") if n.strip()]
            for n in names:
                out[n] = ""
        else:
            for n in names:
                out[n] = (out[n] + " " + ln.strip()).strip()
    return out


def n_sentences(text: str) -> int:
    """Count the sentences of a description, split after ``.``, ``!`` or ``?`` and a space.

    Parameters
    ----------
    text : str
        The description.

    Returns
    -------
    n : int
        Number of sentences, 0 for an empty description.
    """
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def _params(fn: ast.FunctionDef) -> List[str]:
    """List a function's parameter names, ``self`` and ``cls`` left out.

    Parameters
    ----------
    fn : ast.FunctionDef
        The function's node.

    Returns
    -------
    names : list of str
        Positional-only, ordinary, keyword-only, ``*args`` and ``**kwargs`` names, in that order.
    """
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    if a.vararg:
        names.append(a.vararg.arg)
    if a.kwarg:
        names.append(a.kwarg.arg)
    return [n for n in names if n not in ("self", "cls")]


def _own_nodes(fn: ast.AST):
    """Walk the nodes of a function's body, its nested functions, classes and lambdas left out.

    Parameters
    ----------
    fn : ast.AST
        The function's node.

    Yields
    ------
    node : ast.AST
        Each node of the body that belongs to the function itself.
    """
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _returns_value(fn: ast.AST) -> Tuple[bool, bool]:
    """Tell whether a function returns a value and whether it is a generator.

    Parameters
    ----------
    fn : ast.AST
        The function's node.

    Returns
    -------
    ret : bool
        True when a ``return`` gives a value other than None.
    gen : bool
        True when the body has a ``yield`` or ``yield from``.
    """
    ret = gen = False
    for node in _own_nodes(fn):
        if isinstance(node, ast.Return) and node.value is not None and not (
                isinstance(node.value, ast.Constant) and node.value.value is None):
            ret = True
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            gen = True
    return ret, gen


#: calls that write a file by their name alone, the package's own writers among them (``durable``)
_WRITE_CALLS = {"savefig", "writeto", "to_csv", "to_parquet", "write_text", "write_bytes", "append_line",
                "repair_tail"}
#: calls that write a file by their module and name, such as ``json.dump``
_WRITE_MODULE_CALLS = {("json", "dump"), ("pickle", "dump"), ("np", "save"), ("np", "savez"),
                       ("np", "savez_compressed"), ("np", "savetxt"), ("numpy", "save"), ("numpy", "savez"),
                       ("numpy", "savez_compressed"), ("numpy", "savetxt"), ("os", "replace"), ("os", "rename"),
                       ("shutil", "copy"), ("shutil", "copy2"), ("shutil", "copyfile"), ("shutil", "copytree"),
                       ("shutil", "move"), ("durable", "write")}


def _writes_file(fn: ast.AST) -> bool:
    """Tell whether a function's own body writes a file.

    Parameters
    ----------
    fn : ast.AST
        The function's node.

    Returns
    -------
    writes : bool
        True for an ``open`` with a mode that writes, appends or creates, or a call in
        :data:`_WRITE_CALLS` or :data:`_WRITE_MODULE_CALLS`.
    """
    for node in _own_nodes(fn):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
        if name == "open":
            mode = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "mode"),
                                                                 None)
            if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and set(mode.value) & set("wax+"):
                return True
        elif name in _WRITE_CALLS:
            return True
        elif isinstance(f, ast.Attribute):
            base = f.value
            mod = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else "")
            if (mod, name) in _WRITE_MODULE_CALLS:
                return True
    return False


#: method calls that change the object they are called on, a list, dict, set, deque, queue or event
_MUTATORS = {"append", "extend", "insert", "pop", "popitem", "remove", "clear", "update", "setdefault", "sort",
             "reverse", "add", "discard", "fill", "put", "put_nowait", "move_to_end", "appendleft", "extendleft",
             "popleft", "set"}
#: methods whose changes to their instance are what they are for, which the state check leaves out
_STATE_SKIP = {"__init__", "__post_init__", "__new__", "__setstate__", "__del__"}


def _chain_root(node: ast.AST) -> Optional[Tuple[str, Optional[str]]]:
    """Return the name an attribute or item chain starts from, and the chain's first attribute.

    Parameters
    ----------
    node : ast.AST
        The chain's node, such as ``self.a[k].b``.

    Returns
    -------
    root : tuple of (str, str or None) or None
        ``("self", "a")`` for ``self.a[k].b``, ``("x", None)`` for ``x[k]``, None when the node is no
        chain on a name.
    """
    chain = []
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        chain.append(node)
        node = node.value
    if not chain or not isinstance(node, ast.Name):
        return None
    first = chain[-1]
    return node.id, (first.attr if isinstance(first, ast.Attribute) else None)


def _targets(node: ast.AST) -> List[ast.AST]:
    """List what an assignment, an augmented assignment or a ``del`` writes to, tuples unpacked.

    Parameters
    ----------
    node : ast.AST
        The statement's node.

    Returns
    -------
    targets : list of ast.AST
        Each name, attribute or item written, empty for any other node and for an annotation alone.
    """
    if isinstance(node, (ast.Assign, ast.Delete)):
        todo = list(node.targets)
    elif isinstance(node, ast.AugAssign) or (isinstance(node, ast.AnnAssign) and node.value is not None):
        todo = [node.target]
    else:
        return []
    out = []
    while todo:
        t = todo.pop()
        if isinstance(t, (ast.Tuple, ast.List)):
            todo.extend(t.elts)
        elif isinstance(t, ast.Starred):
            todo.append(t.value)
        else:
            out.append(t)
    return out


def _changed_state(fn: ast.AST, module_names: Iterable[str] = ()) -> List[str]:
    """List the state a function's own body changes, each of which its Returns or Yields section names.

    The state is an attribute of the instance or class (``self.a = ...``, ``self.a[k] = ...``,
    ``self.a.append(...)``), a module-level variable (assigned under ``global``, or changed through an
    item, an attribute or a call of :data:`_MUTATORS`), and a parameter changed in place the same ways.  A
    parameter or a module-level name the body binds to a name of its own is taken for a local copy, and
    ``**kwargs`` is a dict of the call's own.

    Parameters
    ----------
    fn : ast.AST
        The function's node.
    module_names : iterable of str, default ()
        The names the function's module assigns at its top level.

    Returns
    -------
    names : list of str
        The attributes, module-level names and parameters changed, in the order first seen, empty for the
        methods of :data:`_STATE_SKIP`.
    """
    if fn.name in _STATE_SKIP:
        return []
    a = fn.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    me = pos[0] if pos and pos[0] in ("self", "cls") else None
    params = set(_params(fn)) - ({a.kwarg.arg} if a.kwarg else set())
    mods = set(module_names)
    glob, bound = set(), set()
    for node in _own_nodes(fn):
        if isinstance(node, ast.Global):
            glob.update(node.names)
        if isinstance(node, (ast.For, ast.AsyncFor)):
            tg = [node.target]
        elif isinstance(node, ast.withitem):
            tg = [node.optional_vars] if node.optional_vars is not None else []
        elif isinstance(node, ast.NamedExpr):
            tg = [node.target]
        else:
            tg = _targets(node)
        while tg:
            t = tg.pop()
            if isinstance(t, (ast.Tuple, ast.List)):
                tg.extend(t.elts)
            elif isinstance(t, ast.Starred):
                tg.append(t.value)
            elif isinstance(t, ast.Name):
                bound.add(t.id)
    out: List[str] = []

    def owner(root: Tuple[str, Optional[str]]) -> None:
        base, attr = root
        if me is not None and base == me:
            name = attr
        elif base in params and base not in bound:
            name = base
        elif base in mods and base not in params and (base in glob or base not in bound):
            name = base
        else:
            name = None
        if name and name not in out:
            out.append(name)

    for node in _own_nodes(fn):
        for t in _targets(node):
            if isinstance(t, ast.Name):
                if t.id in glob and t.id not in out:
                    out.append(t.id)
                continue
            root = _chain_root(t)
            if root is not None:
                owner(root)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
            v = node.func.value
            root = (v.id, None) if isinstance(v, ast.Name) else _chain_root(v)
            if root is not None:
                owner(root)
    return out


def _module_names(tree: ast.Module) -> List[str]:
    """List the names a module assigns at its top level.

    Parameters
    ----------
    tree : ast.Module
        The module's tree.

    Returns
    -------
    names : list of str
        Each name assigned or annotated with a value, tuples unpacked, functions, classes and imports left out.
    """
    out: List[str] = []
    for node in tree.body:
        for t in _targets(node):
            if isinstance(t, ast.Name) and t.id not in out:
                out.append(t.id)
    return out


def _decorators(fn: ast.AST) -> List[str]:
    """List the names of a function's or class's decorators.

    Parameters
    ----------
    fn : ast.AST
        The function's or class's node.

    Returns
    -------
    out : list of str
        Each decorator's last name, such as ``"property"`` for ``@property`` and ``"setter"`` for
        ``@x.setter``.
    """
    out = []
    for d in getattr(fn, "decorator_list", []):
        if isinstance(d, ast.Name):
            out.append(d.id)
        elif isinstance(d, ast.Attribute):
            out.append(d.attr)
        elif isinstance(d, ast.Call):
            f = d.func
            out.append(f.id if isinstance(f, ast.Name) else getattr(f, "attr", ""))
    return out


def _check_entries(where: str, sec: Dict[str, List[str]], title: str, need: List[str], problems: List[str]) -> None:
    """Check that a section has an entry of 1 to 3 sentences for each name needed.

    Parameters
    ----------
    where : str
        Location of the docstring, ``module:line name``, that starts each problem.
    sec : dict of str to list of str
        The docstring's sections, as :func:`sections` gives them.
    title : str
        Title of the section to check, such as ``"Parameters"``.
    need : list of str
        Names that must have an entry.
    problems : list of str
        List the problems found are appended to.

    Returns
    -------
    problems : list of str
        Each problem found appended.
    """
    got = entries(sec.get(title, []))
    for n in need:
        if n not in got:
            problems.append(f"{where}: no {title} entry for {n!r}")
        else:
            k = n_sentences(got[n])
            if not 1 <= k <= 3:
                problems.append(f"{where}: {title} entry {n!r} has {k} sentences")


def _check_function(where: str, fn: ast.AST, problems: List[str], class_doc: Optional[str] = None,
                    module_names: Iterable[str] = ()) -> None:
    """Check a function's or method's docstring against the rule.

    Parameters
    ----------
    where : str
        Location of the function, ``module:line name``, that starts each problem.
    fn : ast.AST
        The function's node.
    problems : list of str
        List the problems found are appended to.
    class_doc : str or None, default None
        Docstring of the class a method belongs to, where an ``__init__`` without its own
        docstring may document its parameters.  None for a module-level function.
    module_names : iterable of str, default ()
        The names the function's module assigns at its top level (:func:`_module_names`), for the state
        check (:func:`_changed_state`).

    Returns
    -------
    problems : list of str
        Each problem found appended.
    """
    doc = ast.get_docstring(fn)
    params = _params(fn)
    if not doc:
        if fn.name == "__init__" and class_doc is not None:
            _check_entries(where, sections(class_doc), "Parameters", params, problems)
            return
        problems.append(f"{where}: no docstring")
        return
    sec = sections(doc)
    if not "".join(sec.get("", [])).strip():
        problems.append(f"{where}: no summary before the sections")
    decos = _decorators(fn)
    if "property" in decos or "setter" in decos or "cached_property" in decos:
        return
    if params:
        _check_entries(where, sec, "Parameters", params, problems)
    ret, gen = _returns_value(fn)
    if gen:
        if "Yields" not in sec:
            problems.append(f"{where}: a generator without a Yields section")
        else:
            _check_entries(where, sec, "Yields", list(entries(sec["Yields"])), problems)
    elif ret:
        if "Returns" not in sec:
            problems.append(f"{where}: returns a value but has no Returns section")
        else:
            got = entries(sec["Returns"])
            if not got:
                problems.append(f"{where}: an empty Returns section")
            _check_entries(where, sec, "Returns", list(got), problems)
    elif _writes_file(fn):
        if "Returns" not in sec:
            problems.append(f"{where}: writes a file but has no Returns section")
        else:
            got = entries(sec["Returns"])
            if not got:
                problems.append(f"{where}: an empty Returns section")
            _check_entries(where, sec, "Returns", list(got), problems)
    changed = _changed_state(fn, module_names)
    if changed:
        r_got, y_got = entries(sec.get("Returns", [])), entries(sec.get("Yields", []))
        for n in changed:
            if n not in r_got and n not in y_got:
                problems.append(f"{where}: changes {n!r} but no Returns or Yields entry names it")
        if not (ret or (not gen and _writes_file(fn))):
            _check_entries(where, sec, "Returns", [n for n in changed if n in r_got], problems)
        if not gen:
            _check_entries(where, sec, "Yields", [n for n in changed if n in y_got and n not in r_got], problems)


def _is_dataclass(node: ast.ClassDef) -> bool:
    """Tell whether a class is decorated as a dataclass.

    Parameters
    ----------
    node : ast.ClassDef
        The class's node.

    Returns
    -------
    is_dc : bool
        True when one of its decorators is named ``dataclass``.
    """
    return "dataclass" in _decorators(node)


def _fields(node: ast.ClassDef) -> List[str]:
    """List a dataclass's fields, its ``ClassVar`` annotations left out.

    Parameters
    ----------
    node : ast.ClassDef
        The class's node.

    Returns
    -------
    out : list of str
        Names of the annotated class attributes, in order.
    """
    out = []
    for st in node.body:
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            ann = ast.unparse(st.annotation) if hasattr(ast, "unparse") else ""
            if "ClassVar" not in ann:
                out.append(st.target.id)
    return out


def check_module(path: str) -> List[str]:
    """List everything a module lacks under the rule.

    Parameters
    ----------
    path : str
        Path of the module relative to the repository's top directory, such as
        ``"klip_tpe/klip.py"``.

    Returns
    -------
    problems : list of str
        One line per problem, ``module:line name: what is missing``, empty when the module follows
        the rule.
    """
    src = open(os.path.join(ROOT, path)).read()
    tree = ast.parse(src)
    problems: List[str] = []
    mods = _module_names(tree)

    def visit_class(node: ast.ClassDef, prefix: str) -> None:
        where = f"{path}:{node.lineno} {prefix}{node.name}"
        cdoc = ast.get_docstring(node)
        if not cdoc:
            problems.append(f"{where}: no docstring")
        elif _is_dataclass(node):
            sec = sections(cdoc)
            title = "Attributes" if "Attributes" in sec else "Parameters"
            _check_entries(where, sec, title, _fields(node), problems)
        for st in node.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _check_function(f"{path}:{st.lineno} {prefix}{node.name}.{st.name}", st, problems, class_doc=cdoc,
                                module_names=mods)
            elif isinstance(st, ast.ClassDef):
                visit_class(st, f"{prefix}{node.name}.")

    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_function(f"{path}:{st.lineno} {st.name}", st, problems, module_names=mods)
        elif isinstance(st, ast.ClassDef):
            visit_class(st, "")
    return problems


@pytest.mark.parametrize("path", DONE)
def test_a_finished_module_follows_the_documentation_rule(path):
    """Check each module in ``DONE`` against the rule.

    Parameters
    ----------
    path : str
        Path of the module, from ``DONE``.
    """
    problems = check_module(path)
    assert not problems, f"{len(problems)} problem(s):\n" + "\n".join(problems[:60])


def test_the_checker_finds_what_is_missing(tmp_path):
    """Check that the checker reports what a faulty module lacks.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory from pytest, where the faulty module is written.

    Returns
    -------
    bad.py : file
        The faulty module, written in ``tmp_path``.
    """
    bad = tmp_path / "bad.py"
    bad.write_text('''
def f(a, b=2):
    """Does a thing.

    Parameters
    ----------
    a : int
        The first.  It counts.  It matters.  It is long.
    """
    return a + b

class C:
    def m(self):
        return 1

def w(path):
    \"\"\"Writes a thing.

    Parameters
    ----------
    path : str
        The file.
    \"\"\"
    with open(path, "a") as f:
        f.write("x")

def r(path):
    \"\"\"Reads a thing.

    Parameters
    ----------
    path : str
        The file.
    \"\"\"
    with open(path) as f:
        f.read()
''')
    old = globals()["ROOT"]
    try:
        globals()["ROOT"] = str(tmp_path)
        got = "\n".join(check_module("bad.py"))
    finally:
        globals()["ROOT"] = old
    assert "no Parameters entry for 'b'" in got and "'a' has 4 sentences" in got
    assert "returns a value but has no Returns section" in got
    assert "C: no docstring" in got and "C.m: no docstring" in got
    assert "w: writes a file but has no Returns section" in got and " r: " not in got


def test_the_checker_finds_state_changed_without_an_entry(tmp_path):
    """Check that the checker asks an entry of each attribute, module-level name and parameter a body changes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory from pytest, where the module is written.

    Returns
    -------
    state.py : file
        The module, written in ``tmp_path``.
    """
    (tmp_path / "state.py").write_text('''
_CACHE = {}
_N = 0


class K:
    """A class.
    """

    def __init__(self):
        self.a = 0

    def bump(self):
        """Count one more, and remember the call.
        """
        self.a += 1
        self.calls.append(1)

    def told(self):
        """Count one more.

        Returns
        -------
        a : int
            One more.
        """
        self.a += 1


def fill(d, key, **kw):
    """Fill a dict and the cache.

    Parameters
    ----------
    d : dict
        The dict.
    key : str
        The key.
    kw : dict
        More, ignored.
    """
    global _N
    _N += 1
    d[key] = 1
    _CACHE.setdefault(key, 1)
    kw.pop("x", None)


def copy(d):
    """Fill a copy.

    Parameters
    ----------
    d : dict
        The dict.

    Returns
    -------
    d : dict
        The copy, filled.
    """
    d = dict(d)
    d["k"] = 1
    return d


def shadow(key):
    """Fill a dict of its own named as the cache.

    Parameters
    ----------
    key : str
        The key.
    """
    _CACHE = {}
    _CACHE[key] = 1
''')
    old = globals()["ROOT"]
    try:
        globals()["ROOT"] = str(tmp_path)
        got = check_module("state.py")
    finally:
        globals()["ROOT"] = old
    text = "\n".join(got)
    for name in ("K.bump: changes 'a'", "K.bump: changes 'calls'", "fill: changes '_N'", "fill: changes 'd'",
                 "fill: changes '_CACHE'"):
        assert name in text, text
    assert "kw" not in text and " K.told:" not in text and " copy:" not in text and " shadow:" not in text, text
    assert len(got) == 5, text


if __name__ == "__main__":
    for p in sys.argv[1:]:
        found = check_module(p)
        print(f"{p}: {len(found)} problem(s)")
        for line in found:
            print("  " + line)
