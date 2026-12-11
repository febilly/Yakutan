"""Windows 远程推理服务端 (winutils / server_windows / launcher) 纯逻辑单测。

不加载任何模型、不绑定网络端口（winutils 端口探测使用临时监听器）。
可直接用 pytest 运行，也可作为普通脚本运行（无 pytest 环境时）。
"""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RS_DIR = ROOT / "remote_inference_service"
for _p in (str(ROOT), str(RS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import winutils  # noqa: E402
from remote_inference_service.server import ASREngineManager, ASRSessionState, _model_status, parse_args


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_get_local_ips_returns_ipv4_list():
    ips = winutils.get_local_ips()
    assert isinstance(ips, list) and ips
    for ip in ips:
        assert ":" not in ip  # 仅 IPv4


def test_check_port_in_use_detects_listener_and_free_port():
    free_port = _free_port()
    assert winutils.check_port_in_use(free_port) is False

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = int(srv.getsockname()[1])
        assert winutils.check_port_in_use(port) is True


def test_check_dependencies_returns_installed_and_missing_labels():
    installed, missing = winutils.check_dependencies()
    # 测试环境至少装了 numpy/websockets（server_windows 顶层已导入）
    assert any(label.startswith("numpy") for label in installed)
    assert all(isinstance(label, str) for label in missing)


def test_model_status_reports_fixed_models_and_pinned_runtime(tmp_path):
    from local_inference.model_manager import HYMT3_DIR_NAME, HYMT3_MODEL_FILE, qwen3_required_paths

    assert set(_model_status(tmp_path)) == {"qwen3-asr", "hymt3-1.8b"}
    model = tmp_path / HYMT3_DIR_NAME / HYMT3_MODEL_FILE
    model.parent.mkdir()
    model.write_bytes(b"x")
    assert not _model_status(tmp_path)["hymt3-1.8b"]["ready"]

    for path in qwen3_required_paths(tmp_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert all(model["ready"] for model in _model_status(tmp_path).values())
    assert not _model_status(tmp_path, external_mt_ready=False)["hymt3-1.8b"]["ready"]


def test_parse_args_defaults_are_loopback_and_warmup():
    with patch.object(sys, "argv", ["server_windows.py"]):
        args = parse_args()
    assert args.host == "127.0.0.1"
    assert args.port == 18775
    assert args.warmup
    with patch.object(sys, "argv", ["server_windows.py", "--no-warmup"]):
        assert not parse_args().warmup


def test_session_state_is_independent():
    first, second = ASRSessionState(), ASRSessionState()
    first.draft_tokens.append(1)
    assert first.context == second.context == ""
    assert not second.draft_tokens


def test_single_context_switches_language_and_draft_with_each_session(monkeypatch):
    class FakeEngine:
        def set_language(self, language):
            self.language = language

        def set_corpus_text(self, text):
            self.corpus = text

        def set_context(self, text):
            self.context = text

        def transcribe(self, audio, *, update_context):
            events.append((self.language, self.corpus, list(self._draft_tokens)))
            self._draft_tokens.append(audio)
            return {"text": "test"}

    events = []
    manager = ASREngineManager(use_microbatch=False, qwen_workers=16, qwen_batch_wait_ms=80)
    monkeypatch.setattr(manager, "_load_qwen_base", FakeEngine)

    async def exercise():
        first, second = ASRSessionState(), ASRSessionState()
        for state, audio, language in [(first, 1, "ja"), (second, 2, "en"), (first, 3, "ja")]:
            await manager.transcribe("qwen3-asr", state, audio, {"language": language, "corpus_text": language})
        assert first.draft_tokens == [1, 3] and second.draft_tokens == [2]

    asyncio.run(exercise())
    assert events == [("ja", "ja", []), ("en", "en", []), ("ja", "ja", [1])]
