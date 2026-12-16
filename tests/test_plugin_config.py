"""Plugin config coercion: junk in config.yaml must not break registration.

``register()`` runs before any handler exists, so a raised config error takes the whole
Telegram adapter's Business Mode wiring down with it. Each numeric setting falls back to
its default instead.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from telegram_business_plugin import _as_float, _as_int


class _Ctx:
    """The parts of the plugin context register() uses; config comes through get_config, as in the gateway."""

    def __init__(self, config=None) -> None:
        self.wire = None
        self.config = config or {}

    def get_config(self, key):
        return self.config.get(key)

    def register_telegram_handler(self, fn) -> None:
        self.wire = fn

    def register_auxiliary_task(self, *a, **kw) -> None:
        pass

    def register_tool(self, **kw) -> None:
        pass


class _Bot:
    async def send_message(self, **kw):
        return SimpleNamespace(message_id=1)


class _App:
    def __init__(self) -> None:
        self.handlers = []

    def add_handler(self, handler, group=0) -> None:
        self.handlers.append((handler, group))


class TestCoercion:
    def test_float_default_on_junk(self):
        assert _as_float("soon", 8.0) == 8.0
        assert _as_float(None, 8.0) == 8.0
        assert _as_float(["x"], 8.0) == 8.0
        assert _as_float("2.5", 8.0) == 2.5

    def test_int_default_on_junk(self):
        assert _as_int("lots", 4000) == 4000
        assert _as_int(None, 4000) == 4000
        assert _as_int("1_200", 4000) == 1200


class TestRegisterSurvivesJunkConfig:
    def test_junk_values_still_register_and_wire(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from telegram_business_plugin import register

        # Every value below would raise a bare float()/int().
        ctx = _Ctx({"debounce_seconds": "soon", "draft_ttl_hours": [24], "max_customer_text_chars": "lots",
                    "owner_persona": 123})
        register(ctx)  # must not raise
        assert ctx.wire is not None

        app = _App()
        ctx.wire(app, SimpleNamespace(_bot=_Bot()))
        assert app.handlers

    def test_valid_values_are_applied(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from telegram_business_plugin import register

        ctx = _Ctx({"debounce_seconds": "3"})
        register(ctx)

        seen = {}

        async def _noop(**kw):
            return SimpleNamespace(message_id=1)

        adapter = SimpleNamespace(_bot=_Bot())
        app = _App()
        # Capture the manager the wiring builds, then fire one customer message with
        # zero debounce so the draft path runs immediately.
        from telegram_business_plugin import manager as biz

        original_init = biz.BusinessModeManager.__init__

        def _spy_init(self, **kw):
            seen.update(kw)
            original_init(self, **kw)

        monkeypatch.setattr(biz.BusinessModeManager, "__init__", _spy_init)
        ctx.wire(app, adapter)
        assert seen["debounce_seconds"] == 3.0
