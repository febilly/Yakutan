"""Tests for the Hy-MT3 StreamRevise translation backend."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from streaming_translation.api.hymt2 import HyMT2API

INIT_OK = {"type": "init_ok", "protocol_version": 2, "service": "text_translation"}
TRANSLATION_OK = {"type": "translation", "text": "前半句，后半句。"}


class FakeWS:
    """A minimal stand-in for ``websockets.sync.client.ClientConnection``."""

    def __init__(self, replies=None, recv_error=None):
        self.sent: list[str] = []
        self.replies = list(replies or [])
        self.recv_error = recv_error  # exception raised once on the 1st recv
        self.closed = False

    def send(self, message):
        self.sent.append(message)

    def recv(self, timeout=None):
        if self.recv_error is not None:
            exc = self.recv_error
            self.recv_error = None
            raise exc
        if not self.replies:
            raise RuntimeError("no more server replies queued")
        reply = self.replies.pop(0)
        return json.dumps(reply, ensure_ascii=False)

    def close(self):
        self.closed = True


def _conn(ws):
    """Return a connect factory that always returns *ws* (ignores args)."""
    return lambda *args, **kwargs: ws


def _decoded(ws: FakeWS, index: int = -1) -> dict:
    return json.loads(ws.sent[index])


def _make_api(url="ws://127.0.0.1:18765", **kwargs):
    return HyMT2API(backend="api", websocket_url=url, max_retries=0, **kwargs)


def test_missing_websocket_address_returns_error():
    result = _make_api(url="  ").translate("こんにちは", "ja", "zh")
    assert result.startswith("[ERROR]") and "WebSocket" in result


def test_init_and_stateful_text_revisions():
    ws = FakeWS(replies=[
        INIT_OK, {"type": "translation", "text": "前半句，"},
        TRANSLATION_OK, TRANSLATION_OK,
    ])
    with patch("streaming_translation.api.hymt2._sync_ws_connect", side_effect=_conn(ws)):
        api = _make_api()
        assert api.translate("前半は", "ja", "zh-TW", is_partial=True) == "前半句，"
        assert api.translate("前半はこれです。", "ja", "zh-TW") == TRANSLATION_OK["text"]
        api.translate("次の文です。", "ja", "zh-TW")
    assert _decoded(ws, 0) == {"type": "init", "protocol_version": 2, "service": "text_translation"}
    assert _decoded(ws, 1) == {
        "type": "translate_text", "is_final": False, "source": "前半は", "target_lang": "zh-hant",
        "previous_translation": "", "history": [],
    }
    assert _decoded(ws, 2)["previous_translation"] == "前半句，"
    assert _decoded(ws, 2)["is_final"]
    assert _decoded(ws, 3)["history"] == ["前半はこれです。"]
    assert _decoded(ws, 3)["previous_translation"] == ""


def test_explicit_history_is_source_only_without_speaker_label():
    ws = FakeWS(replies=[INIT_OK, TRANSLATION_OK])
    with patch("streaming_translation.api.hymt2._sync_ws_connect", side_effect=_conn(ws)):
        _make_api().translate("Next", "en", "ja", context_pairs=[
            {"source": "[Others] First", "target": ""},
            {"source": "[Me] Second", "target": "二番目"},
        ])
    assert _decoded(ws)["history"] == ["First", "Second"]


def test_v1_endpoint_is_rejected_and_closed():
    ws = FakeWS(replies=[dict(INIT_OK, protocol_version=1)])
    with patch("streaming_translation.api.hymt2._sync_ws_connect", side_effect=_conn(ws)):
        assert _make_api().translate("hello", "en", "zh").startswith("[ERROR]")
    assert ws.closed and len(ws.sent) == 1


def test_server_error_and_reconnect_after_transport_failure():
    first = FakeWS(replies=[INIT_OK, {"type": "error", "message": "test error"}])
    second = FakeWS(replies=[INIT_OK, TRANSLATION_OK])
    with patch("streaming_translation.api.hymt2._sync_ws_connect", side_effect=[first, second]):
        api = _make_api()
        assert "test error" in api.translate("hello", "en", "zh")
        assert api.translate("hello", "en", "zh").startswith("[ERROR]")
        assert first.closed
        assert api.translate("hello", "en", "zh") == TRANSLATION_OK["text"]
        api.close()
    assert second.closed


class TestPipelineIntegration:
    def test_reinit_builds_hymt2_api_with_url(self):
        from streaming_translation import (
            TRANSLATION_API_CLASS_REGISTRY,
            TranslationConfig,
            reinitialize_translator,
        )

        class State:
            pass

        state = State()
        cfg = TranslationConfig(
            target_language="zh",
            translation_api_type="hymt2",
            hymt2_websocket_url="ws://127.0.0.1:18765",
        )
        reinitialize_translator(state, cfg)
        assert isinstance(state.translation_api, HyMT2API)
        assert state.translation_api.websocket_url == "ws://127.0.0.1:18765"
        assert TRANSLATION_API_CLASS_REGISTRY["hymt2"] is HyMT2API

    def test_config_from_module_maps_websocket_url(self):
        from streaming_translation import config_from_module

        class Module:
            HYMT2_WEBSOCKET_URL = "ws://192.168.1.5:18765"
            HYMT2_TIMEOUT_SECONDS = 15
            HYMT2_MAX_RETRIES = 5

        cfg = config_from_module(Module())
        assert cfg.hymt2_websocket_url == "ws://192.168.1.5:18765"
        assert cfg.hymt2_timeout == 15.0
        assert cfg.hymt2_max_retries == 5

    def test_reinit_builds_hymt2_api_with_local_backend(self):
        from streaming_translation import (
            TranslationConfig,
            reinitialize_translator,
        )

        class State:
            pass

        state = State()
        cfg = TranslationConfig(
            target_language="zh",
            translation_api_type="hymt2",
            hymt2_backend="local",
        )
        reinitialize_translator(state, cfg)
        assert isinstance(state.translation_api, HyMT2API)
        assert state.translation_api.backend == "local"

    def test_local_device_reaches_api_and_defaults_to_auto(self):
        from streaming_translation import (
            TranslationConfig,
            config_from_module,
            reinitialize_translator,
        )

        class Module:
            HYMT2_BACKEND = "local"

        assert config_from_module(Module()).hymt2_local_device == "auto"

        for raw, expected in (
            ("CPU", "cpu"),
            ("gpu", "auto"),          # 旧值：等价于自动挑一张 GPU
            ("Vulkan:1", "vulkan:1"),
            ("vulkan:x", "auto"),     # 非法索引回退
            (None, "auto"),
        ):
            class DeviceModule:
                HYMT2_BACKEND = "local"
                HYMT2_LOCAL_DEVICE = raw

            assert config_from_module(DeviceModule()).hymt2_local_device == expected, raw

        class State:
            pass

        state = State()
        reinitialize_translator(
            state,
            TranslationConfig(
                target_language="zh",
                translation_api_type="hymt2",
                hymt2_backend="local",
                hymt2_local_device="cpu",
            ),
        )
        assert state.translation_api.local_device == "cpu"

    def test_switching_local_device_is_seen_as_config_change(self):
        """热重载走 _is_primary_config_changed；漏掉该字段会继续用旧设备上的引擎。"""
        from streaming_translation import TranslationConfig, reinitialize_translator
        from streaming_translation.pipeline import _is_primary_config_changed

        def cfg_for(device):
            return TranslationConfig(
                target_language="zh",
                translation_api_type="hymt2",
                hymt2_backend="local",
                hymt2_local_device=device,
            )

        class State:
            pass

        state = State()
        reinitialize_translator(state, cfg_for("gpu"))

        assert _is_primary_config_changed(state, cfg_for("gpu")) is False
        assert _is_primary_config_changed(state, cfg_for("cpu")) is True

        reinitialize_translator(state, cfg_for("cpu"))
        assert state.translation_api.local_device == "cpu"


# ── Local Backend & Model Manager ──────────────────────────────────────

class TestLocalBackend:
    def test_local_backend_missing_model_returns_error(self):
        api = HyMT2API(backend="local", model_path="nonexistent_model.gguf")
        res = api.translate("Hello", source_language="en", target_language="zh")
        assert res.startswith("[ERROR]")

    def test_local_backend_translates_and_revises(self):
        api = HyMT2API(backend="local")
        # Mock _local_engine to test revision prompt logic
        class FakeLocalEngine:
            def __init__(self):
                self.prompts = []
                self.drafts = []
            def generate(self, prompt, max_tokens=128, draft=None, **kwargs):
                self.prompts.append(prompt)
                self.drafts.append(draft)
                if "Hello" in prompt and "world" not in prompt:
                    return "你好", [1, 2]
                elif "world" in prompt:
                    return "你好世界", [1, 2, 3]
                return "翻译结果", [9]

        fake_engine = FakeLocalEngine()
        api._local_engine = fake_engine

        # Step 1: partial
        out1 = api.translate("Hello", source_language="en", target_language="zh", is_partial=True)
        assert out1 == "你好"
        assert len(fake_engine.prompts) == 1

        # Step 2: revised partial
        out2 = api.translate("Hello world", source_language="en", target_language="zh", is_partial=False)
        assert out2 == "你好世界"
        assert len(fake_engine.prompts) == 2
        assert "上一版译文：\n你好" in fake_engine.prompts[1]

    def test_final_runs_streamrevise_completion_even_when_source_is_unchanged(self):
        class FakeLocalEngine:
            def __init__(self):
                self.calls = []

            def generate(self, prompt, **kwargs):
                self.calls.append(prompt)
                return f"译文{len(self.calls)}", [1]

        api = HyMT2API(backend="local")
        api._local_engine = engine = FakeLocalEngine()
        assert api.translate("Hi", "en", "zh", is_partial=True) == "译文1"
        assert api.translate("Hi", "en", "zh") == "译文2"
        assert "状态：本句结束" in engine.calls[-1]
        assert api._history[-1] == ["Hi", "译文2"]

    def test_final_not_reused_when_source_or_language_changes(self):
        class FakeLocalEngine:
            def __init__(self):
                self.calls = 0
            def generate(self, prompt, max_tokens=128, draft=None, **kwargs):
                self.calls += 1
                return "ok", [1]

        # 原文变了 → 不能复用
        api = HyMT2API(backend="local")
        fake_engine = FakeLocalEngine()
        api._local_engine = fake_engine
        api.translate("Hi", source_language="en", target_language="zh", is_partial=True)
        out = api.translate("Hi there", source_language="en", target_language="zh", is_partial=False)
        assert out == "ok"
        assert fake_engine.calls == 2

        # 源语言变化（同原文）→ 也不能复用
        api2 = HyMT2API(backend="local")
        fake_engine2 = FakeLocalEngine()
        api2._local_engine = fake_engine2
        api2.translate("Hi", source_language="en", target_language="zh", is_partial=True)
        out2 = api2.translate("Hi", source_language="ja", target_language="zh", is_partial=False)
        assert out2 == "ok"
        assert fake_engine2.calls == 2

    def test_model_manager_hymt2_helpers(self):
        from local_inference.model_manager import (
            get_all_local_models_status,
            get_hymt2_model_path,
            get_hymt2_status,
            is_hymt2_cached,
        )
        status = get_hymt2_status()
        assert status["engine"] == "hymt2"
        assert "ready" in status

        all_status = get_all_local_models_status()
        assert "asr" in all_status
        assert "translation" in all_status
        assert "hymt2" in all_status["translation"]


# ── Local engine lifecycle (shared instance / refcount / prewarm) ──────────

class TestLocalEngineLifecycle:
    @pytest.fixture(autouse=True)
    def _clean_engine_registry(self):
        from streaming_translation.api.hymt2 import (
            _local_engine_registry,
            _local_engine_registry_lock,
        )
        with _local_engine_registry_lock:
            _local_engine_registry.clear()
        yield
        with _local_engine_registry_lock:
            _local_engine_registry.clear()

    @staticmethod
    def _fake_engine_class():
        instances: list = []

        class FakeLocalEngine:
            def __init__(self, model_path=None, device="auto"):
                self.device = device
                self.model = object()
                self.ctx = object()
                self._engine_lock = threading.Lock()
                instances.append(self)

        return FakeLocalEngine, instances

    def test_acquire_release_refcount_and_dispose(self):
        from streaming_translation.api.hymt2 import (
            acquire_local_engine,
            release_local_engine,
        )
        fake_cls, instances = self._fake_engine_class()
        with patch("streaming_translation.api.hymt2.HyMT2LocalEngine", fake_cls):
            e1 = acquire_local_engine(device="cpu")
            e2 = acquire_local_engine(device="cpu")
            assert e1 is e2
            assert len(instances) == 1

            # 不同运行位置 → 独立实例
            e3 = acquire_local_engine(device="auto")
            assert e3 is not e1
            assert len(instances) == 2

            # 第一个引用释放 → 尚未归零，不卸载
            assert release_local_engine(e1) is False
            assert instances[0].model is not None
            # 最后一个引用释放 → 真正卸载（通过 __del__ 释放模型/上下文）
            assert release_local_engine(e2) is True
            assert instances[0].model is None
            assert instances[0].ctx is None
            assert release_local_engine(e3) is True

    def test_api_load_unload_shares_engine(self):
        fake_cls, instances = self._fake_engine_class()
        with patch("streaming_translation.api.hymt2.HyMT2LocalEngine", fake_cls):
            api = HyMT2API(backend="local", local_device="cpu")
            assert api.load_local_engine() is True
            assert api._local_engine is not None
            assert api.load_local_engine() is True  # 幂等

            api2 = HyMT2API(backend="local", local_device="cpu")
            assert api2.load_local_engine() is True
            assert api2._local_engine is api._local_engine
            assert len(instances) == 1

            assert api.unload_local_engine() is True
            assert api._local_engine is None
            assert api2._local_engine is not None  # 仍被 api2 持有
            assert instances[0].model is not None

            assert api2.unload_local_engine() is True
            assert instances[0].model is None
            assert instances[0].ctx is None
            assert api2.unload_local_engine() is False  # 无引用可释放

            # 非 local 后端不参与加载
            api3 = HyMT2API(backend="api")
            assert api3.load_local_engine() is False
            assert api3.unload_local_engine() is False
            assert len(instances) == 1

    def test_pipeline_reinit_shares_and_frees_engine(self):
        from streaming_translation import (
            TranslationConfig,
            prewarm_local_engines,
            reinitialize_translator,
        )
        fake_cls, instances = self._fake_engine_class()
        cfg_local = dict(
            target_language="zh",
            secondary_target_language="ja",
            translation_api_type="hymt2",
            hymt2_backend="local",
        )
        with patch("streaming_translation.api.hymt2.HyMT2LocalEngine", fake_cls):
            state = SimpleNamespace()
            # 服务启动路径：reinitialize 本身不加载，prewarm 立即加载
            reinitialize_translator(state, TranslationConfig(**cfg_local))
            assert state.translation_api._local_engine is None
            prewarm_local_engines(state)
            assert len(instances) == 1
            assert state.translation_api._local_engine is (
                state.secondary_translation_api._local_engine
            )

            # 切换到 api 后端：旧引擎引用全部释放 → 真正卸载
            reinitialize_translator(
                state,
                TranslationConfig(
                    target_language="zh",
                    translation_api_type="hymt2",
                    hymt2_backend="api",
                ),
            )
            assert instances[0].model is None
            assert instances[0].ctx is None
            assert state.translation_api._local_engine is None

            # 切回 local 并预载：加载新实例
            reinitialize_translator(state, TranslationConfig(**cfg_local))
            prewarm_local_engines(state)
            assert len(instances) == 2
            assert state.translation_api._local_engine is instances[1]
            assert state.secondary_translation_api._local_engine is instances[1]

    def test_runtime_status_reflects_load_state(self):
        from streaming_translation.api.hymt2 import get_local_engine_runtime_status
        fake_cls, instances = self._fake_engine_class()
        with patch("streaming_translation.api.hymt2.HyMT2LocalEngine", fake_cls):
            api = HyMT2API(backend="local", local_device="cpu")
            assert get_local_engine_runtime_status()["loaded"] is False

            api.load_local_engine()
            status = get_local_engine_runtime_status()
            assert status["loaded"] is True
            assert status["loading"] is False
            assert status["engines"][0]["refcount"] == 1

            api.unload_local_engine()
            assert get_local_engine_runtime_status()["loaded"] is False

    def test_failed_load_is_retried_on_next_request(self):
        from streaming_translation.api.hymt2 import (
            acquire_local_engine,
            get_local_engine_runtime_status,
            release_local_engine,
        )
        attempts = {"n": 0}

        class FailingEngine:
            def __init__(self, model_path=None, device="auto"):
                attempts["n"] += 1
                self.model = object()
                self.ctx = object()
                self._engine_lock = threading.Lock()
                if attempts["n"] == 1:
                    raise RuntimeError("load boom")

            def generate(self, prompt, max_tokens=128, draft=None, **kwargs):
                return "ok", [1]

        with patch("streaming_translation.api.hymt2.HyMT2LocalEngine", FailingEngine):
            # 首次加载失败：抛异常，注册表不残留已加载实例
            with pytest.raises(RuntimeError):
                acquire_local_engine(device="cpu")
            assert get_local_engine_runtime_status()["loaded"] is False

            # 之后请求自动重试加载并成功
            api = HyMT2API(backend="local", local_device="cpu")
            assert api.translate("hi", target_language="zh") == "ok"
            assert get_local_engine_runtime_status()["loaded"] is True
            assert api._local_engine is not None
            assert api.unload_local_engine() is True
            assert release_local_engine(api._local_engine) is False
            assert api._local_engine is None
            assert get_local_engine_runtime_status()["loaded"] is False

    def test_config_switch_during_load_does_not_leak(self):
        """加载进行中被热重载替换：旧引用立即释放，最终仅剩 1 个有效引擎。"""
        import time

        from streaming_translation.api.hymt2 import get_local_engine_runtime_status
        from streaming_translation.pipeline import (
            prewarm_local_engines,
            release_local_engines,
        )

        instances: list = []
        started = threading.Event()

        class SlowEngine:
            def __init__(self, model_path=None, device="auto"):
                self.model = object()
                self.ctx = object()
                self._engine_lock = threading.Lock()
                instances.append(self)
                started.set()
                time.sleep(0.2)

        with patch("streaming_translation.api.hymt2.HyMT2LocalEngine", SlowEngine):
            state = SimpleNamespace()
            api1 = HyMT2API(backend="local", local_device="cpu")
            state.translation_api = api1

            prewarm_t = threading.Thread(
                target=prewarm_local_engines, args=(state,)
            )
            prewarm_t.start()
            started.wait(5)
            time.sleep(0.05)

            # 加载中途切换：旧实例失去挂载，新实例接管
            release_local_engines(state)
            api2 = HyMT2API(backend="local", local_device="cpu")
            state.translation_api = api2

            prewarm_t.join()
            # 被替换的旧 API 必须已放弃引用
            assert api1._local_engine is None

            # 切换后再次预载：新 API 必须拿到可用引擎（不得拿到已卸载实例）
            prewarm_local_engines(state)
            assert api2._local_engine is not None
            assert api2._local_engine.ctx is not None
            assert get_local_engine_runtime_status()["loaded"] is True

            # 收尾释放后注册表应为空（无泄漏）
            release_local_engines(state)
            assert get_local_engine_runtime_status()["loaded"] is False
            assert api2._local_engine is None

        assert len(instances) <= 2
        assert all(
            e.ctx is None for e in instances if e is not api2._local_engine
        )

    def test_persistent_load_failure_reports_error(self):
        class AlwaysFailingEngine:
            def __init__(self, model_path=None, device="auto"):
                raise RuntimeError("no gguf available")

        with patch(
            "streaming_translation.api.hymt2.HyMT2LocalEngine",
            AlwaysFailingEngine,
        ):
            api = HyMT2API(backend="local", local_device="cpu")
            for _ in range(2):
                assert api.translate("hi", target_language="zh").startswith(
                    "[ERROR]"
                )
            # 加载不成功后不会持有引用，卸载也应无副作用
            assert api._local_engine is None
            assert api.unload_local_engine() is False
