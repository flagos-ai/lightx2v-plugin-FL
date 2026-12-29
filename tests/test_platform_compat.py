"""The public hook keeps legacy single-stage and deferred two-stage hosts."""

from lightx2v_fl import platform_compat as compat

TWO_STAGE = """
def _load_platform_plugins(eps):
    loaders = []
    for ep in eps:
        loader = ep.load()()
        if callable(loader):
            loaders.append((ep.name, loader))
    return loaders

def set_ai_device(eps):
    loaders = _load_platform_plugins(eps)
    init_ai_device()
    for name, callback in loaders:
        callback()
"""


def test_two_stage_hook_detection():
    assert compat.source_has_two_stage_hooks(TWO_STAGE)
    assert compat.source_has_two_stage_hooks(
        TWO_STAGE.replace(
            "if callable(loader):", "if callable(loader) and ep.name == selected:"
        )
    )
    assert not compat.source_has_two_stage_hooks(
        TWO_STAGE.replace(
            "if callable(loader):", "if callable(loader) or ep.name == selected:"
        )
    )
    assert not compat.source_has_two_stage_hooks(
        TWO_STAGE.replace("        callback()", "        pass")
    )
    assert not compat.source_has_two_stage_hooks(
        TWO_STAGE.replace("    init_ai_device()\n", "") + "\ninit_ai_device()"
    )
    assert not compat.source_has_two_stage_hooks(
        "def _load_platform_plugins(eps):\n    for ep in eps: ep.load()()"
    )
    assert not compat.source_has_two_stage_hooks("invalid python!")


def test_registration_contract(monkeypatch):
    import lightx2v_fl as plugin

    calls = []
    monkeypatch.setattr(
        plugin,
        "register_platform",
        lambda: calls.append("device") or (lambda: calls.append("ops")),
    )
    monkeypatch.setattr(plugin, "_register_ops", lambda: calls.append("ops"))
    monkeypatch.setattr(plugin, "host_supports_two_stage_hooks", lambda: False)
    monkeypatch.setattr(plugin, "host_device_initialized", lambda: False)
    assert plugin.register() is None
    assert calls == ["ops"]
    calls.clear()
    monkeypatch.setattr(plugin, "host_supports_two_stage_hooks", lambda: True)
    loader = plugin.register()
    assert calls == ["device"]
    loader()
    assert calls == ["device", "ops"]
    calls.clear()
    monkeypatch.setattr(plugin, "host_device_initialized", lambda: True)
    assert plugin.register() is None
    assert calls == ["ops"]


def test_plugin_first_two_stage_host(tmp_path):
    """Exercise the import order used by python -m lightx2v_fl.models.magi2.entry."""
    import os
    import subprocess
    import sys

    import pytest

    if not compat.host_supports_two_stage_hooks():
        pytest.skip("Requires the two-stage LightX2V host")
    # Use a fresh interpreter. The main pytest process may have loaded the
    # device through a different entry point or a test fixture.
    script = """
import sys
import lightx2v_fl
assert 'lightx2v_fl.device' not in sys.modules
import lightx2v_platform
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER
assert AI_DEVICE and 'flagos' in PLATFORM_DEVICE_REGISTER
lightx2v_fl.register()
assert lightx2v_fl._REGISTERED
"""
    subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, LIGHTX2V_FL_AUTO_REGISTER="1"),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )
