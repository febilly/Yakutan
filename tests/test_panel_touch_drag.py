"""Tests for floating panel touch-drag support."""

from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import panel_app


def test_panel_api_move_window_only_when_floating():
    window = MagicMock()
    floating_api = panel_app.PanelApi(floating_mode=True)
    floating_api.attach_window(window)

    assert floating_api.is_floating() is True
    floating_api.move_window(123.6, 45.2)
    window.move.assert_called_once_with(124, 45)

    non_floating_window = MagicMock()
    non_floating_api = panel_app.PanelApi(floating_mode=False)
    non_floating_api.attach_window(non_floating_window)

    assert non_floating_api.is_floating() is False
    non_floating_api.move_window(100, 200)
    non_floating_window.move.assert_not_called()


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


def test_panel_template_includes_touch_drag_support():
    from ui import app as ui_app

    response = ui_app.app.test_client().get("/panel?floating=1")
    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "touch-action: none;" in html
    assert "initTouchWindowDrag" in html
    assert "pywebviewMoveWindow" in html
    assert "pointerdown" in html
    assert "pointermove" in html
