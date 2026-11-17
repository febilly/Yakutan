import sys
import ctypes
import webview
import logging
from urllib.parse import parse_qs, urlparse

DEFAULT_PANEL_WIDTH = 600
WINDOW_TITLE_BAR_HEIGHT = 32
PANEL_CONTENT_HEIGHT_TWO_LINES = 147 - WINDOW_TITLE_BAR_HEIGHT
PANEL_CONTENT_HEIGHT_THREE_LINES = 170 - WINDOW_TITLE_BAR_HEIGHT
QUICK_LANG_BAR_HEIGHT = 27


def _parse_panel_width(raw_value):
    try:
        return max(300, int(raw_value))
    except Exception:
        return DEFAULT_PANEL_WIDTH


def _should_show_quick_lang_bar(url):
    try:
        params = parse_qs(urlparse(url).query)
        raw_value = (params.get('quick_lang_bar') or [None])[0]
        if raw_value is None:
            return True
        return raw_value.strip().lower() not in {'', '0', 'false', 'no', 'off'}
    except Exception:
        return True


class PanelApi:
    def __init__(self):
        self._window = None

    def attach_window(self, window):
        self._window = window

    def close_window(self):
        if self._window is not None:
            self._window.destroy()


SCENE_DEBUG_WIDTH = 460
SCENE_DEBUG_HEIGHT = 250


def scene_debug_main(url):
    """VRChat 场景调试悬浮窗：无边框、置顶，固定尺寸。"""
    panel_api = PanelApi()
    window = webview.create_window(
        title='Yakutan Scene Debug',
        url=url,
        width=SCENE_DEBUG_WIDTH,
        height=SCENE_DEBUG_HEIGHT,
        frameless=True,
        on_top=True,
        resizable=True,
        hidden=True,
        js_api=panel_api,
    )
    panel_api.attach_window(window)

    def on_started():
        window.resize(SCENE_DEBUG_WIDTH, SCENE_DEBUG_HEIGHT)
        window.show()

    logging.getLogger('pywebview').setLevel(logging.ERROR)
    webview.start(func=on_started)


def main(argv=None):
    args = argv if argv is not None else sys.argv

    if len(args) >= 2 and args[1] == '--scene-debug':
        url = args[2] if len(args) >= 3 else "http://127.0.0.1:5001/scene-debug"
        return scene_debug_main(url)

    if len(args) < 2:
        url = "http://127.0.0.1:5001/panel"
    else:
        url = args[1]

    show_reverse_translation = len(args) >= 3 and args[2] == "reverse-on"
    floating_mode = len(args) >= 4 and args[3] == "floating-on"
    panel_width = _parse_panel_width(args[4]) if len(args) >= 5 else DEFAULT_PANEL_WIDTH
    show_quick_lang_bar = _should_show_quick_lang_bar(url)
    content_height = PANEL_CONTENT_HEIGHT_THREE_LINES if show_reverse_translation else PANEL_CONTENT_HEIGHT_TWO_LINES
    if not show_quick_lang_bar:
        content_height = max(60, content_height - QUICK_LANG_BAR_HEIGHT)
    initial_height = content_height if floating_mode else content_height + WINDOW_TITLE_BAR_HEIGHT

    panel_api = PanelApi()

    # 先隐藏创建，等 resize 到正确物理像素尺寸后再显示，避免闪烁
    window = webview.create_window(
        title='Yakutan Status Panel',
        url=url,
        width=panel_width,
        height=initial_height,
        frameless=floating_mode,
        on_top=floating_mode,
        resizable=True,
        hidden=True,
        js_api=panel_api,
    )
    panel_api.attach_window(window)

    def on_started():
        # pywebview 的 AutoScaleMode.Dpi 缩放行为不一致，
        # 这里用 resize() (直接调 SetWindowPos) 强制设为正确的尺寸
        window.resize(panel_width, initial_height)
        window.show()

    logging.getLogger('pywebview').setLevel(logging.ERROR)
    webview.start(func=on_started)

if __name__ == '__main__':
    main()
