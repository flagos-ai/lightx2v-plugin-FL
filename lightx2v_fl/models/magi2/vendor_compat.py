# SPDX-License-Identifier: Apache-2.0
"""Scoped MUSA import adaptation for the MAGI-2 host capability contract.

The Ulysses layout uses a vendor rsqrt intrinsic in a Triton JIT function.
The L2 module may register its original CUDA-only custom-op schema, but its
CUDA sqrt/div intrinsics are not exposed as MUSA operators. Adapt only the
exact import node and reject other libdevice usages or changed dispatch.
No global CUDA namespace alias, no host file edits, and no rewritten pyc.
"""
import ast
from contextlib import contextmanager
import importlib.abc
import importlib.machinery
import sys


_TARGETS = {
    "lightx2v.common.ops.attn.kernels.ulysses_layout": {"rsqrt"},
    "lightx2v.common.ops.norm.l2_normalize": {"sqrt_rn", "div_rn"},
}
_VENDOR_MODULES = {"triton.language.extra.cuda", "triton.language.extra.musa"}


def adapt_vendor_import(fullname, source):
    if fullname not in _TARGETS:
        raise ImportError(f"Unsupported MAGI-2 vendor import target: {fullname}")
    tree = ast.parse(source, filename=fullname)
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
               and n.module in _VENDOR_MODULES
               and any(a.name == "libdevice" for a in n.names)]
    if (len(imports) != 1 or imports[0] not in tree.body or len(imports[0].names) != 1
            or imports[0].names[0].name != "libdevice" or imports[0].names[0].asname is not None):
        raise ImportError(f"Unsupported libdevice import contract: {fullname}")
    seen = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == "libdevice":
            parent = parents.get(n)
            if not isinstance(parent, ast.Attribute) or parent.value is not n:
                raise ImportError(f"Unsupported libdevice reference: {fullname}")
            seen.add(parent.attr)
            scope = parent
            while scope in parents and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = parents[scope]
            if not isinstance(scope, ast.FunctionDef) or not any(
                    isinstance(d, ast.Attribute) and isinstance(d.value, ast.Name)
                    and d.value.id == "triton" and d.attr == "jit" for d in scope.decorator_list):
                raise ImportError(f"libdevice access must remain inside a Triton JIT kernel: {fullname}")
    if not seen or not seen <= _TARGETS[fullname]:
        raise ImportError(f"Unsupported libdevice intrinsic contract: {fullname}")
    if fullname.endswith(".l2_normalize"):
        registrations = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Attribute) and n.func.attr == "custom_op"]
        if not registrations or any(not any(k.arg == "device_types"
                                             and isinstance(k.value, ast.Constant)
                                             and k.value.value == "cuda" for k in n.keywords)
                                    for n in registrations):
            raise ImportError("L2 normalization must remain explicitly CUDA-only")
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "register_kernel" for n in ast.walk(tree)):
            raise ImportError("Unsupported additional L2 device registration")
    imports[0].module = "triton.language.extra.musa"
    return tree


class _VendorSource(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        src = self.get_data(self.path)
        return compile(adapt_vendor_import(fullname, src), self.path, "exec")


class _VendorFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            raise ImportError(f"Expected Python source for {fullname}")
        spec.loader = _VendorSource(fullname, spec.origin)
        return spec


@contextmanager
def musa_vendor_imports(device):
    if device not in ("musa", "privateuseone"):
        yield
        return
    from triton.language.extra.musa import libdevice
    if not callable(getattr(libdevice, "rsqrt", None)):
        raise ImportError("Required MUSA libdevice rsqrt unavailable")
    finder = _VendorFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
