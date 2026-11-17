"""VRChat scene context: addressee inference, LLM-only plumbing, prompt, panel."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


from streaming_translation.api.base import BaseTranslationAPI
from streaming_translation.core import context_aware
from streaming_translation.core.context_aware import ContextAwareTranslator
from vrchat_scene import SceneTracker, name_variants


class _Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _player(speaker_id, name, distance, bearing=None, facing_me=None):
    return {
        "speaker_id": speaker_id, "name": name, "distance_m": distance,
        "bearing_deg": bearing, "facing_me_deg": facing_me,
    }


def _scene(*players, gaze=True, active=True):
    return {"type": "SCENE_STATE", "players": list(players), "gaze_valid": gaze, "active": active}


@pytest.fixture
def clock():
    return _Clock()


@pytest.fixture
def enabled():
    return {"value": True}


@pytest.fixture
def tracker(clock, enabled):
    return SceneTracker(enabled_provider=lambda: enabled["value"], clock=clock)


def _speak(tracker, clock, text, seconds=1.5, *, scene=None):
    """Simulate one user utterance: partials while scene samples arrive."""
    tracker.note_user_speech(text[:1], is_final=False)
    steps = max(1, int(seconds / 0.5))
    for _ in range(steps):
        if scene is not None:
            tracker.update_scene(scene)
        clock.advance(0.5)
    tracker.note_user_speech(text, is_final=True)


# ----- addressee inference -----


def test_facing_a_player_is_a_high_confidence_addressee(tracker, clock):
    scene = _scene(_player("usr_a", "Alice", 1.8, bearing=5), _player("usr_b", "Bob", 3.0, bearing=70))
    tracker.update_scene(scene)
    _speak(tracker, clock, "你明天来吗", scene=scene)
    addressee = tracker.infer_addressee("你明天来吗")
    assert addressee.kind == "person" and addressee.name == "Alice"
    assert addressee.confidence == "high"


def test_facing_someone_out_of_reach_does_not_count(tracker, clock):
    scene = _scene(_player("usr_a", "Alice", 6.5, bearing=0), _player("usr_b", "Bob", 4.5, bearing=120))
    tracker.update_scene(scene)
    _speak(tracker, clock, "hi", scene=scene)
    assert tracker.infer_addressee("hi") is None


def test_calling_a_name_wins_over_facing(tracker, clock):
    scene = _scene(_player("usr_a", "Alice", 1.8, bearing=0), _player("usr_b", "Bob_VR", 3.0, bearing=90))
    tracker.update_scene(scene)
    _speak(tracker, clock, "bob, come here", scene=scene)
    addressee = tracker.infer_addressee("bob, come here")
    assert addressee.name == "Bob_VR" and addressee.confidence == "high"
    assert "by name" in addressee.reason


def test_ambiguous_name_match_is_ignored(tracker, clock):
    scene = _scene(_player("usr_a", "Sam Lee", 1.8), _player("usr_b", "Sam Park", 2.0), gaze=False)
    tracker.update_scene(scene)
    _speak(tracker, clock, "sam?", scene=scene)
    assert tracker.infer_addressee("sam?") is None


def test_turn_taking_from_someone_looking_at_me(tracker, clock):
    scene = _scene(_player("usr_a", "Alice", 2.0), _player("usr_b", "Bob", 2.5), gaze=False)
    tracker.update_scene(scene)
    tracker.record_foreign({"source_text": "明日も来る？", "speaker_id": "usr_a",
                            "speaker_name": "Alice", "distance_m": 2.0, "facing_me_deg": 10})
    clock.advance(2.0)
    _speak(tracker, clock, "应该会吧", scene=scene)
    addressee = tracker.infer_addressee("应该会吧")
    assert addressee.name == "Alice" and addressee.confidence == "high"


def test_turn_taking_without_eye_contact_is_medium(tracker, clock):
    scene = _scene(_player("usr_a", "Alice", 2.0), _player("usr_b", "Bob", 2.5), gaze=False)
    tracker.update_scene(scene)
    tracker.record_foreign({"source_text": "anyone?", "speaker_id": "usr_b",
                            "speaker_name": "Bob", "distance_m": 2.5, "facing_me_deg": 90})
    clock.advance(1.0)
    _speak(tracker, clock, "me", scene=scene)
    addressee = tracker.infer_addressee("me")
    assert addressee.name == "Bob" and addressee.confidence == "medium"


def test_old_turn_is_forgotten(tracker, clock):
    scene = _scene(_player("usr_a", "Alice", 2.0), _player("usr_b", "Bob", 2.5), gaze=False)
    tracker.update_scene(scene)
    tracker.record_foreign({"source_text": "hey", "speaker_id": "usr_a", "speaker_name": "Alice",
                            "distance_m": 2.0, "facing_me_deg": 0})
    clock.advance(10.0)
    _speak(tracker, clock, "yes", scene=scene)
    assert tracker.infer_addressee("yes") is None


def test_second_sentence_keeps_the_previous_addressee(tracker, clock):
    scene = _scene(_player("usr_a", "Alice", 1.5, bearing=0), _player("usr_b", "Bob", 2.0, bearing=90))
    tracker.update_scene(scene)
    _speak(tracker, clock, "first", scene=scene)
    tracker.scene_for_translation("first")
    tracker.record_own("first", "最初")
    # Now the user turns away from everyone but keeps talking.
    away = _scene(_player("usr_a", "Alice", 1.5, bearing=150), _player("usr_b", "Bob", 2.0, bearing=-150))
    clock.advance(1.0)
    _speak(tracker, clock, "second", scene=away)
    addressee = tracker.infer_addressee("second")
    assert addressee.name == "Alice" and addressee.confidence == "medium"


def test_only_player_nearby_is_medium(tracker, clock):
    scene = _scene(_player("usr_a", "Alice", 3.0), gaze=False)
    tracker.update_scene(scene)
    _speak(tracker, clock, "hi", scene=scene)
    addressee = tracker.infer_addressee("hi")
    assert addressee.name == "Alice" and addressee.confidence == "medium"


def test_crowd_without_focus_is_the_group(tracker, clock):
    scene = _scene(*[_player(f"usr_{i}", f"P{i}", 2.0 + i, bearing=90) for i in range(3)])
    tracker.update_scene(scene)
    _speak(tracker, clock, "你们好", scene=scene)
    addressee = tracker.infer_addressee("你们好")
    assert addressee.kind == "group" and addressee.confidence == "medium"


def test_disabled_stale_or_stopped_scene_gives_nothing(tracker, clock, enabled):
    scene = _scene(_player("usr_a", "Alice", 1.5, bearing=0))
    tracker.update_scene(scene)
    _speak(tracker, clock, "hi", scene=scene)
    enabled["value"] = False
    assert tracker.scene_for_translation("hi") is None
    enabled["value"] = True
    assert tracker.scene_for_translation("hi") is not None
    clock.advance(10.0)
    assert tracker.scene_for_translation("hi") is None
    tracker.update_scene(scene)
    tracker.update_scene(_scene(active=False))
    assert tracker.scene_for_translation("hi") is None


def test_far_chatter_stays_out_of_the_conversation(tracker, clock):
    tracker.update_scene(_scene(_player("usr_a", "Alice", 2.0)))
    tracker.record_foreign({"source_text": "far away", "speaker_id": "usr_z", "speaker_name": "Zed",
                            "distance_m": 12.0, "facing_me_deg": 100})
    tracker.record_foreign({"source_text": "close", "speaker_id": "usr_a", "speaker_name": "Alice",
                            "distance_m": 2.0, "facing_me_deg": 5})
    tracker.record_foreign({"source_text": "no geometry", "speaker_id": "usr_q"})
    scene = tracker.scene_for_translation("ok")
    assert [line["text"] for line in scene["conversation"]] == ["close"]
    assert scene["conversation"][0]["to"] == "me"


def test_record_own_dedupes_secondary_translation(tracker, clock):
    tracker.update_scene(_scene(_player("usr_a", "Alice", 1.0, bearing=0)))
    _speak(tracker, clock, "hello", scene=_scene(_player("usr_a", "Alice", 1.0, bearing=0)))
    tracker.scene_for_translation("hello")
    tracker.record_own("hello", "こんにちは")
    tracker.record_own("hello", "안녕")
    lines = tracker.scene_for_translation("next")["conversation"]
    assert lines == [{"speaker": "me", "to": "Alice", "text": "hello", "translation": "こんにちは"}]


def test_name_variants():
    assert "bob" in name_variants("Bob_VR")
    assert "vr" not in name_variants("Bob_VR")
    assert "さくら" in name_variants("さくら・VR")


def test_debug_snapshot_reports_pose_gaze_and_inference(tracker, clock):
    scene = _scene(
        _player("usr_a", "Alice", 1.5, bearing=-5, facing_me=10),
        _player("usr_b", "Bob", 3.0, bearing=100),
        _player("usr_c", "Cara", 2.0),
    )
    scene.update(local_yaw=90.0, local_head_yaw=-20.0, local_gaze_yaw=110.0)
    tracker.update_scene(scene)
    tracker.record_foreign({"source_text": "hey", "speaker_id": "usr_a", "speaker_name": "Alice",
                            "distance_m": 1.5, "facing_me_deg": 10})
    tracker.note_user_speech("h", is_final=False)
    clock.advance(0.5)
    tracker.update_scene(scene)

    debug = tracker.debug_snapshot()
    assert debug["active"] and debug["enabled"] and debug["speaking"]
    assert debug["pose"] == {"local_yaw": 90.0, "local_head_yaw": -20.0, "local_gaze_yaw": 110.0}
    alice, bob, cara = debug["players"]
    assert alice["in_cone"] and alice["looking_at_me"] and alice["spoke_ago_s"] == 0.5
    assert not bob["in_cone"] and cara["bearing_deg"] is None
    assert debug["facing"]["name"] == "Alice" and debug["facing"]["dwell"] == 1.0
    assert debug["live"]["name"] == "Alice" and debug["live"]["confidence"] == "high"
    assert debug["last"] is None

    tracker.scene_for_translation("hi")
    clock.advance(1.0)
    debug = tracker.debug_snapshot()
    assert debug["last"]["addressee"]["name"] == "Alice" and debug["last"]["ago_s"] == 1.0
    assert debug["recent"][-1]["speaker"] == "Alice" and debug["recent"][-1]["to"] == "me"

    tracker.update_scene(_scene(active=False))
    debug = tracker.debug_snapshot()
    assert not debug["active"] and debug["live"] is None and debug["pose"] == {}


def test_scene_debug_routes():
    from ui.app import app

    client = app.test_client()
    assert client.get("/scene-debug").status_code == 200
    response = client.get("/api/vrchat-scene/debug")
    assert response.status_code == 200
    assert set(response.get_json()) >= {"active", "pose", "players", "live", "last", "recent"}


# ----- only LLM backends see the scene -----


class _RecordingAPI(BaseTranslationAPI):
    SUPPORTS_CONTEXT = True

    def __init__(self):
        self.calls = []

    def translate(self, text, source_language="auto", target_language="zh-CN",
                  context=None, context_pairs=None, **kwargs):
        self.calls.append(kwargs)
        return "translated"


class _SceneAPI(_RecordingAPI):
    SUPPORTS_SCENE_CONTEXT = True


class _FakeProvider:
    def __init__(self):
        self.recorded = []

    def scene_for_translation(self, text):
        return {"addressee": None, "nearby": [], "conversation": []}

    def record_own(self, source, translation):
        self.recorded.append((source, translation))


@pytest.fixture
def provider(monkeypatch):
    fake = _FakeProvider()
    monkeypatch.setattr(context_aware, "_scene_provider", fake)
    return fake


def test_scene_reaches_only_scene_capable_apis(provider):
    plain, llm = _RecordingAPI(), _SceneAPI()
    ContextAwareTranslator(plain).translate("hi", record_history=False)
    ContextAwareTranslator(llm).translate("hi", record_history=False)
    assert "scene" not in plain.calls[0]
    assert llm.calls[0]["scene"] == {"addressee": None, "nearby": [], "conversation": []}


def test_own_history_is_recorded_for_scene_capable_apis(provider):
    ContextAwareTranslator(_RecordingAPI()).append_history_entry("a", "A")
    llm = ContextAwareTranslator(_SceneAPI())
    llm.append_history_entry("b", "B")
    llm.append_history_entry("c", "C", speaker="others")
    assert provider.recorded == [("b", "B")]


def test_context_aware_off_disables_scene(provider):
    llm = _SceneAPI()
    ContextAwareTranslator(llm, context_aware=False).translate("hi", record_history=False)
    assert "scene" not in llm.calls[0]


# ----- prompt -----


def _openrouter(mock_openai, reply="たぶん行くよ"):
    choice = MagicMock()
    choice.message.content = reply
    completion = MagicMock(choices=[choice])
    client = MagicMock()
    client.chat.completions.create.return_value = completion
    mock_openai.return_value = client
    from streaming_translation.api.openrouter import OpenRouterAPI
    return OpenRouterAPI(base_url="https://test.ai/v1", model="m", api_key="k", proxy_url=None), client


@patch("streaming_translation.api.openrouter.OpenAI")
def test_prompt_contains_scene_block_and_rules(mock_openai):
    api, client = _openrouter(mock_openai)
    scene = {
        "addressee": {"kind": "person", "name": "Alice", "confidence": "high",
                      "reason": "you are facing Alice, 1.8 m away"},
        "nearby": [{"name": "Bob", "distance_m": 4.0}],
        "conversation": [
            {"speaker": "Alice", "to": "me", "text": "明日も来る？"},
            {"speaker": "me", "to": "Alice", "text": "也许", "translation": "かも"},
            {"speaker": "Bob", "to": None, "text": "lol"},
        ],
    }
    api.translate(
        "应该会吧", target_language="ja", context_pairs=[
            {"source": "[Others] lol", "target": "", "speaker": "others"},
            {"source": "[Me] 也许", "target": "かも", "speaker": "me"},
            {"source": "[Me] 早上好", "target": "おはよう", "speaker": "me"},
        ], scene=scene,
    )
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    system, user = messages[0]["content"], messages[1]["content"]
    assert "Conversation scene rules" in system and "あなた" in system
    assert "Addressee of the message to translate: Alice (you are facing Alice, 1.8 m away)" in user
    assert "Other players nearby: Bob (4.0 m)" in user
    assert "[Alice → speaker] 明日も来る？" in user
    assert "[speaker → Alice] 也许  (translated as: かも)" in user
    assert "[Bob] lol" in user
    # Others' lines and repeated own lines leave the plain history block.
    assert "[Others] lol" not in user and "Source: [Me] 也许" not in user
    assert "Source: [Me] 早上好" in user
    assert user.rstrip().endswith("Translate this: 应该会吧")


@patch("streaming_translation.api.openrouter.OpenAI")
def test_medium_and_group_addressees_are_marked_possible(mock_openai):
    from streaming_translation.api.openrouter import OpenRouterAPI
    block = OpenRouterAPI._format_scene_block({
        "addressee": {"kind": "group", "confidence": "medium", "reason": "3 players nearby"},
    })
    assert "possibly the group of nearby players (3 players nearby)" in block
    block = OpenRouterAPI._format_scene_block({"addressee": None})
    assert "Addressee of the message to translate: unknown" in block


@patch("streaming_translation.api.openrouter.OpenAI")
def test_prompt_without_scene_is_unchanged(mock_openai):
    api, client = _openrouter(mock_openai)
    api.translate("hi", target_language="ja", context_pairs=[
        {"source": "[Others] lol", "target": "", "speaker": "others"},
    ])
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert "Conversation scene rules" not in messages[0]["content"]
    assert "CONVERSATION_SCENE" not in messages[1]["content"]
    assert "[Others] lol" in messages[1]["content"]
