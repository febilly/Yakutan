import sys
import ctypes
from ctypes import wintypes
import webview
import logging
from urllib.parse import parse_qs, urlparse

DEFAULT_PANEL_WIDTH = 600
WINDOW_TITLE_BAR_HEIGHT = 32
PANEL_CONTENT_HEIGHT_TWO_LINES = 147 - WINDOW_TITLE_BAR_HEIGHT
PANEL_CONTENT_HEIGHT_THREE_LINES = 170 - WINDOW_TITLE_BAR_HEIGHT
QUICK_LANG_BAR_HEIGHT = 27
GWL_STYLE = -16
WS_MAXIMIZEBOX = 0x00010000
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020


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


def _enable_native_non_client_region(window):
    """在 WebView2 首次导航前启用原生非客户区拖动（app-region: drag），
    由 Windows DWM 接管鼠标/触摸/触控笔拖动，避免 JS 改窗口坐标的反馈抖动。"""
    form = getattr(window, 'native', None)
    browser = getattr(form, 'browser', None)
    wv = getattr(browser, 'webview', None)
    if wv is None:
        return False

    core = getattr(wv, 'CoreWebView2', None)
    if core is not None:
        settings = getattr(core, 'Settings', None)
        if settings is not None and hasattr(settings, 'IsNonClientRegionSupportEnabled'):
            settings.IsNonClientRegionSupportEnabled = True
            return True
        return False

    orig_ready = getattr(browser, 'on_webview_ready', None)
    if orig_ready is None:
        return False

    def _wrapped_on_webview_ready(sender, args):
        try:
            if getattr(args, 'IsSuccess', False):
                settings = sender.CoreWebView2.Settings
                if hasattr(settings, 'IsNonClientRegionSupportEnabled'):
                    settings.IsNonClientRegionSupportEnabled = True
        except Exception:
            logging.getLogger(__name__).exception(
                'Failed to enable WebView2 non-client region support'
            )
        orig_ready(sender, args)

    wv.CoreWebView2InitializationCompleted -= orig_ready
    wv.CoreWebView2InitializationCompleted += _wrapped_on_webview_ready
    return True


def _disable_window_maximize(window):
    """禁用无边框悬浮窗的最大化样式，防止双击/双点可拖动区域时误触发全屏最大化。"""
    if sys.platform != 'win32':
        return
    form = getattr(window, 'native', None)
    if form is None:
        return

    def _apply():
        try:
            form.MaximizeBox = False
        except Exception:
            pass
        try:
            hwnd = form.Handle.ToInt32()
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(wintypes.HWND(hwnd), GWL_STYLE)
            if style & WS_MAXIMIZEBOX:
                user32.SetWindowLongW(
                    wintypes.HWND(hwnd),
                    GWL_STYLE,
                    ctypes.c_long(style & ~WS_MAXIMIZEBOX),
                )
                user32.SetWindowPos(
                    wintypes.HWND(hwnd),
                    None,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
                )
        except Exception:
            logging.getLogger(__name__).exception('Failed to disable maximize box')

    try:
        if getattr(form, 'InvokeRequired', False):
            from System import Action
            form.Invoke(Action(_apply))
        else:
            _apply()
    except Exception:
        _apply()


class PanelApi:
    def __init__(self, floating_mode=False):
        self._window = None
        self._floating_mode = bool(floating_mode)

    def attach_window(self, window):
        self._window = window

    def is_floating(self):
        return self._floating_mode

    def close_window(self):
        if self._window is not None:
            self._window.destroy()


def main(argv=None):
    args = argv if argv is not None else sys.argv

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
    use_native_floating_drag = floating_mode and sys.platform == 'win32'

    panel_api = PanelApi(floating_mode=floating_mode)

    # 先隐藏创建，等 resize 到正确物理像素尺寸后再显示，避免闪烁
    window = webview.create_window(
        title='Yakutan Status Panel',
        url=url,
        width=panel_width,
        height=initial_height,
        frameless=floating_mode,
        easy_drag=not use_native_floating_drag,
        on_top=floating_mode,
        resizable=True,
        hidden=True,
        js_api=panel_api,
    )
    panel_api.attach_window(window)

    if use_native_floating_drag:
        window.events.before_show += lambda: _enable_native_non_client_region(window)

    def on_started():
        # pywebview 的 AutoScaleMode.Dpi 缩放行为不一致，
        # 这里用 resize() (直接调 SetWindowPos) 强制设为正确的尺寸
        window.resize(panel_width, initial_height)
        if use_native_floating_drag:
            _disable_window_maximize(window)
        window.show()

    logging.getLogger('pywebview').setLevel(logging.ERROR)
    webview.start(func=on_started)

if __name__ == '__main__':
    main()
