# SPDX-License-Identifier: Apache-2.0
"""Detect the optional two-stage host hook without importing operator modules."""
import ast
import importlib.machinery
import sys
from pathlib import Path


def source_has_two_stage_hooks(source):
    """Recognize collection of returned callable loaders and later host execution.

    Unknown or legacy hook layouts retain the existing single-stage contract.
    This intentionally checks behavior, not host commits, hashes or versions.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return False
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    collect = defs.get("_load_platform_plugins")
    initialize = defs.get("set_ai_device")
    if collect is None or initialize is None:
        return False
    returned = {n.value.id for n in ast.walk(collect)
                if isinstance(n, ast.Return) and isinstance(n.value, ast.Name)}
    callbacks = {n.targets[0].id for n in ast.walk(collect)
                 if isinstance(n, ast.Assign) and len(n.targets) == 1
                 and isinstance(n.targets[0], ast.Name)
                 and isinstance(n.value, ast.Call)
                 and isinstance(n.value.func, ast.Call)
                 and isinstance(n.value.func.func, ast.Attribute)
                 and n.value.func.func.attr == "load"}
    # Some hosts combine the callable check with a selected-platform check.
    # Only recognize a positive callable condition, alone or in a conjunction.
    def positive_checks(node):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return [check for value in node.values for check in positive_checks(value)]
        return [node]

    append = False
    for branch in (n for n in ast.walk(collect) if isinstance(n, ast.If)):
        guarded = {n.args[0].id for n in positive_checks(branch.test)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "callable" and len(n.args) == 1
                   and isinstance(n.args[0], ast.Name)}
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "append" and isinstance(n.func.value, ast.Name)
               and n.func.value.id in returned
               and any(isinstance(k, ast.Name) and k.id in callbacks & guarded
                       for a in n.args for k in ast.walk(a))
               for part in branch.body for n in ast.walk(part)):
            append = True
            break
    if not append:
        return False
    assignments = [n for n in ast.walk(initialize)
                   if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name)
                   and isinstance(n.value, ast.Call)
                   and isinstance(n.value.func, ast.Name)
                   and n.value.func.id == "_load_platform_plugins"]
    device_init = [n.lineno for n in ast.walk(initialize)
                   if isinstance(n, ast.Call)
                   and ((isinstance(n.func, ast.Name) and n.func.id == "init_ai_device")
                        or (isinstance(n.func, ast.Attribute) and n.func.attr == "init_ai_device"))]
    for assignment in assignments:
        collected = assignment.targets[0].id
        for loop in ast.walk(initialize):
            if not (isinstance(loop, ast.For) and isinstance(loop.iter, ast.Name)
                    and loop.iter.id == collected
                    and any(assignment.lineno < line < loop.lineno for line in device_init)):
                continue
            targets = {n.id for n in ast.walk(loop.target) if isinstance(n, ast.Name)}
            if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in targets for part in loop.body for n in ast.walk(part)):
                return True
    return False


def host_supports_two_stage_hooks():
    """Read the installed host hook source without importing the host."""
    name = "lightx2v_platform.set_ai_device"
    module = sys.modules.get(name)
    try:
        path = getattr(module, "__file__", None)
        if path and Path(path).is_file():
            return source_has_two_stage_hooks(Path(path).read_text(encoding="utf-8"))
        pkg = importlib.machinery.PathFinder.find_spec("lightx2v_platform")
        if pkg is None or not pkg.submodule_search_locations:
            return False
        spec = importlib.machinery.PathFinder.find_spec(name, pkg.submodule_search_locations)
        if spec is None or not hasattr(spec.loader, "get_source"):
            return False
        return source_has_two_stage_hooks(spec.loader.get_source(name))
    except (OSError, ImportError, UnicodeError, ValueError):
        return False


def host_device_initialized():
    return getattr(sys.modules.get("lightx2v_platform.base.global_var"), "AI_DEVICE", None) is not None
