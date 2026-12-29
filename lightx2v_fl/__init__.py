"""
lightx2v-plugin-fl
==================

A pluggable LightX2V backend built on the FlagOS unified multi-chip stack:

  * **FlagGems** — a Triton operator library that auto-detects the underlying
    vendor (NVIDIA / Ascend / Cambricon / MetaX / MUSA / Kunlun / Iluvatar / ...)
    and runs one set of kernels across all of them.
  * **FlagCX**   — a cross-chip collective communication library exposed as a
    PyTorch ``ProcessGroup`` backend.

Unlike the per-chip directories under ``lightx2v_platform/ops/<chip>/`` — each of
which hand-writes a kernel set for one vendor — ``flagos`` is a *meta-platform*:
a single ``PLATFORM=flagos`` backend that covers every chip FlagOS supports.

Activation
----------
Preferred (once the upstream entry-point hook lands — see
``docs/upstream-entrypoint-hook.md``)::

    pip install lightx2v-plugin-fl
    PLATFORM=flagos python lightx2v/infer.py ...

The platform hook registers the device before framework initialization, then
loads operators. Legacy embedding can explicitly call ``register()`` after
the framework has initialized its device. ``register()`` is idempotent.
"""

from __future__ import annotations

import os

from loguru import logger

from .platform_compat import host_device_initialized, host_supports_two_stage_hooks

_REGISTERED = False


def register_platform():
    """Register the device before the host initializes AI_DEVICE.

    LightX2V's two-stage platform entry point calls the returned loader after
    device initialization and in-tree operator discovery. Do not import
    framework-facing operator registries in this first stage: they snapshot
    the platform registry and some weight templates capture AI_DEVICE.
    """
    # An explicit plugin.register() can also be the first import. In that
    # case let the host discover its entry points before loading device.
    import lightx2v_platform  # noqa: F401

    from . import device  # noqa: F401

    return _register_ops


def register():
    """Keep the legacy entry point; return a deferred loader only for a two-stage host."""
    if host_supports_two_stage_hooks() and not host_device_initialized():
        return register_platform()
    return _register_ops()


def _register_ops() -> None:
    """Wire the FlagOS backend into LightX2V's platform registries.

    Idempotent: call after the host initializes AI_DEVICE, normally via
    the loader returned by register_platform().

    Critical timing note
    --------------------
    ``lightx2v/utils/registry_factory.py`` does, at import time::

        ATTN_WEIGHT_REGISTER.merge(PLATFORM_ATTN_WEIGHT_REGISTER)
        MM_WEIGHT_REGISTER.merge(PLATFORM_MM_WEIGHT_REGISTER)
        ...

    ``merge`` is a one-shot *snapshot copy*. Anything registered into the
    ``PLATFORM_*`` tables *after* that import is invisible to the framework.

    To be robust regardless of import order, our op modules register into the
    *final* ``lightx2v.utils.registry_factory`` tables directly (not the
    ``PLATFORM_*`` staging tables). The device, which is consumed via the
    staging table before merge, is registered eagerly here.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    # 1. Device registration is idempotent; explicit legacy activation may
    #    call register() directly. The two-stage host already ran this.
    register_platform()

    # 2. Operators register into the *final* lightx2v registries (see docstring).
    from .ops import register_ops

    register_ops()

    # 3. Optional: globally patch generic torch aten ops with FlagGems Triton
    #    kernels (softmax, elementwise, ...) that don't go through LightX2V's
    #    weight-template path. Off by default; opt in with LIGHTX2V_FL_GLOBAL_GEMS=1.
    if os.getenv("LIGHTX2V_FL_GLOBAL_GEMS", "0").lower() in ("1", "true"):
        from .enable import enable_global_flaggems

        enable_global_flaggems()

    _REGISTERED = True
    logger.info("[lightx2v-fl] FlagOS backend registered (PLATFORM=flagos).")


# On a two-stage host importing device here would re-enter the host before
# the device decorator has run. Let its entry point own both stages.
if os.getenv("LIGHTX2V_FL_AUTO_REGISTER", "1").lower() in ("1", "true"):
    try:
        if not host_supports_two_stage_hooks() or host_device_initialized():
            register()
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"[lightx2v-fl] auto-register skipped: {exc}")
