"""Only the supported, scoped MUSA import contract may be adapted."""
import ast
import sys
import pytest
from lightx2v_fl.models.magi2.vendor_compat import adapt_vendor_import, musa_vendor_imports

ULYSSES = "lightx2v.common.ops.attn.kernels.ulysses_layout"
L2 = "lightx2v.common.ops.norm.l2_normalize"
SRC = """
from triton.language.extra.cuda import libdevice
@triton.jit
def example(x):
    return libdevice.rsqrt(x)
"""

def test_vendor_import_capability():
    tree = adapt_vendor_import(ULYSSES, SRC)
    assert tree.body[0].module == "triton.language.extra.musa"
    compile(tree, "<test>", "exec")
    for invalid in (SRC.replace("rsqrt", "exp"),
                    SRC.replace("libdevice\n", "libdevice as ld\n"),
                    SRC + "\nother = libdevice.rsqrt\n",
                    SRC.replace("@triton.jit\n", ""),
                    SRC + "\nfrom triton.language.extra.cuda import libdevice\n"):
        with pytest.raises(ImportError):
            adapt_vendor_import(ULYSSES, invalid)

def test_l2_must_remain_cuda_only():
    src = SRC.replace("rsqrt(x)", "div_rn(x, libdevice.sqrt_rn(x))")
    src += '\n@torch.library.custom_op("example::normalize", mutates_args=(), device_types="cuda")\ndef norm(x): return x\n'
    compile(adapt_vendor_import(L2, src), "<test>", "exec")
    with pytest.raises(ImportError):
        adapt_vendor_import(L2, src.replace('device_types="cuda"', 'device_types="musa"'))
    with pytest.raises(ImportError):
        adapt_vendor_import(L2, src + '\nnorm.register_kernel("musa")(norm)\n')

def test_cuda_leaves_import_resolution_unchanged():
    before = tuple(sys.meta_path)
    with musa_vendor_imports("cuda"):
        assert tuple(sys.meta_path) == before
    assert tuple(sys.meta_path) == before
