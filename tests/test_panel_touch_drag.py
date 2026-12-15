"""Tests for floating panel native non-client drag support."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import panel_app


class _FakeEvent:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def __isub__(self, handler):
        self.handlers.remove(handler)
        return self

    def fire(self, *args, **kwargs):
        for handler in list(self.handlers):
            handler(*args, **kwargs)


def test_panel_api_reports_floating_mode():
    floating_api = panel_app.PanelApi(floating_mode=True)
    non_floating_api = panel_app.PanelApi(floating_mode=False)

    assert floating_api.is_floating() is True
    assert non_floating_api.is_floating() is False


def test_enable_native_non_client_region_sets_flag_before_initial_navigation():
    order = []
    settings = SimpleNamespace(IsNonClientRegionSupportEnabled=False)

    def orig_ready(sender, args):
        order.append(("orig_ready", sender.CoreWebView2.Settings.IsNonClientRegionSupportEnabled))

    init_event = _FakeEvent()
    init_event += orig_ready
    wv = SimpleNamespace(
        CoreWebView2=None,
        CoreWebView2InitializationCompleted=init_event,
    )
    browser = SimpleNamespace(webview=wv, on_webview_ready=orig_ready)
    window = SimpleNamespace(native=SimpleNamespace(browser=browser))

    assert panel_app._enable_native_non_client_region(window) is True

    sender = SimpleNamespace(CoreWebView2=SimpleNamespace(Settings=settings))
    init_event.fire(sender, SimpleNamespace(IsSuccess=True))

    assert settings.IsNonClientRegionSupportEnabled is True
    assert order == [("orig_ready", True)]


def test_main_uses_native_drag_for_windows_floating_mode(monkeypatch):
    fake_window = MagicMock()
    fake_window.events = SimpleNamespace(before_show=_FakeEvent())

    monkeypatch.setattr(panel_app.sys, "platform", "win32")
    with patch.object(panel_app.webview, "create_window", return_value=fake_window) as mock_create, \
         patch.object(panel_app.webview, "start") as mock_start:
        panel_app.main([
            "panel_app.py",
            "http://127.0.0.1:5001/panel?floating=1",
            "reverse-off",
            "floating-on",
            "600",
        ])

    assert mock_create.call_args.kwargs["frameless"] is True
    assert mock_create.call_args.kwargs["easy_drag"] is False
    assert len(fake_window.events.before_show.handlers) == 1
    mock_start.assert_called_once()


def test_open_panel_passes_floating_query_param():
    from ui import app as ui_app

    client = ui_app.app.test_client()

    with patch("subprocess.Popen") as mock_popen:
        res_on = client.post("/api/open-panel", json={"floating_mode": True})
        assert res_on.status_code == 200
        cmd_on = mock_popen.call_args[0][0]
        url_on = next(arg for arg in cmd_on if arg.startswith("http://"))
        assert parse_qs(urlparse(url_on).query).get("floating") == ["1"]
        assert "floating-on" in cmd_on

        res_off = client.post("/api/open-panel", json={"floating_mode": False})
        assert res_off.status_code == 200
        cmd_off = mock_popen.call_args[0][0]
        url_off = next(arg for arg in cmd_off if arg.startswith("http://"))
        assert parse_qs(urlparse(url_off).query).get("floating") == ["0"]
        assert "floating-off" in cmd_off


def test_panel_template_uses_native_app_region_drag():
    from ui import app as ui_app

    response = ui_app.app.test_client().get("/panel?floating=1")
    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "app-region: drag;" in html
    assert "-webkit-app-region: drag;" in html
    assert "app-region: no-drag;" in html
    assert "-webkit-app-region: no-drag;" in html
    assert "pywebviewMoveWindow" not in html
