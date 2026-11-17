"""VRChat conversation scene from realtime-subtitle's per-player capture.

realtime-subtitle (per-player mode) sends two kinds of IPC messages:

- ``SCENE_STATE``: players near the local user with distance, the signed
  angle from the user's gaze (``bearing_deg``) and how directly each player
  looks at the user (``facing_me_deg``);
- ``FOREIGN_SPEECH`` with speaker fields: who said a finished sentence and
  where they stood.

This module keeps a short history of both, decides who the user is talking
to while they speak, and builds the scene block the LLM translator uses to
pick pronouns and resolve references. It only feeds LLM backends (see
``ContextAwareTranslator``); other translators never see it.

All rules are deterministic and the thresholds are fixed on purpose: a wrong
addressee is worse than none, so only high/medium confidence results leave
this module.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional

# A scene older than this (the sender heartbeats every 2 s) is ignored.
SCENE_STALE_SECONDS = 6.0
SNAPSHOT_KEEP_SECONDS = 60.0

# "Facing" someone: inside this cone and within this distance.
FACING_ANGLE_DEG = 30.0
FACING_MAX_DISTANCE_M = 4.0
FACING_HIGH_DWELL = 0.7
FACING_MIN_DWELL = 0.5

# Turn-taking: someone who spoke this recently before the user started.
TURN_WINDOW_SECONDS = 6.0
TURN_MAX_DISTANCE_M = 6.0
# Another speaker counts as talking to the user when looking this directly.
FACING_ME_DEG = 35.0

NEARBY_RADIUS_M = 5.0
GROUP_MIN_PLAYERS = 3
# A lone nearby player further round than this is behind the user.
BEHIND_ANGLE_DEG = 90.0

# Lines from other players kept as conversation context.
CONVERSATION_RADIUS_M = 8.0
CONVERSATION_MAX_LINES = 10
CONVERSATION_MAX_AGE_SECONDS = 180.0
PROMPT_NEARBY_MAX = 6

# ASR results trail speech; a fresh utterance started about this much earlier.
ASR_LAG_SECONDS = 0.8
# Without any partial result, estimate the utterance length from its text.
FALLBACK_SECONDS_PER_CHAR = 0.12
FALLBACK_MAX_SECONDS = 8.0
OWN_DUPLICATE_SECONDS = 10.0

_NAME_SPLIT = re.compile(r"[\s_\-.・|/\\()\[\]{}<>~]+")


@dataclass
class ScenePlayer:
    speaker_id: str
    name: str
    distance_m: Optional[float] = None
    bearing_deg: Optional[float] = None
    facing_me_deg: Optional[float] = None


@dataclass
class _Snapshot:
    at: float
    players: List[ScenePlayer]
    gaze_valid: bool


@dataclass
class Utterance:
    at: float
    speaker: str  # "me" or "other"
    text: str
    speaker_id: Optional[str] = None
    name: Optional[str] = None
    translation: str = ""
    to_me: bool = False
    addressee: Optional[str] = None  # me → this name, or "group"
    addressee_id: Optional[str] = None
    distance_m: Optional[float] = None


@dataclass
class Addressee:
    kind: str  # "person" or "group"
    confidence: str  # "high" or "medium"
    reason: str
    name: Optional[str] = None
    speaker_id: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "speaker_id": self.speaker_id,
            "confidence": self.confidence,
            "reason": self.reason,
        }


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _has_cjk(text: str) -> bool:
    return any(
        "぀" <= char <= "ヿ" or "一" <= char <= "鿿" or "가" <= char <= "힯"
        for char in text
    )


def name_variants(name: str) -> List[str]:
    """Spellings of a display name that count as calling that player."""
    name = (name or "").strip().lower()
    if not name:
        return []
    variants = {name}
    for token in _NAME_SPLIT.split(name):
        if len(token) >= 3 or (len(token) >= 2 and _has_cjk(token)):
            variants.add(token)
    return sorted(variants, key=len, reverse=True)


def _contains_name(text: str, variant: str) -> bool:
    if _has_cjk(variant):
        return variant in text
    return re.search(r"(?<![a-z0-9])" + re.escape(variant) + r"(?![a-z0-9])", text) is not None


class SceneTracker:
    def __init__(
        self,
        *,
        enabled_provider: Optional[Callable[[], bool]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.RLock()
        self._enabled_provider = enabled_provider or (lambda: True)
        self._clock = clock
        self._snapshots: Deque[_Snapshot] = deque()
        self._active = False
        self._last_scene_at = 0.0
        self._log: Deque[Utterance] = deque(maxlen=40)
        self._utterance_start: Optional[float] = None
        self._utterance_closed_at: Optional[float] = None
        self._current: Optional[Addressee] = None
        self._pose: Dict[str, Optional[float]] = {}
        self._last_inference: Optional[Dict[str, Any]] = None

    # ----- input from the IPC peer -----

    def update_scene(self, message: Dict[str, Any]) -> None:
        now = self._clock()
        with self._lock:
            if not message.get("active", True):
                self._active = False
                self._snapshots.clear()
                self._pose = {}
                return
            self._pose = {
                key: _number(message.get(key))
                for key in ("local_yaw", "local_head_yaw", "local_gaze_yaw")
            }
            players = []
            for entry in message.get("players") or []:
                if not isinstance(entry, dict):
                    continue
                speaker_id = str(entry.get("speaker_id") or "")
                if not speaker_id:
                    continue
                players.append(ScenePlayer(
                    speaker_id=speaker_id,
                    name=str(entry.get("name") or "").strip(),
                    distance_m=_number(entry.get("distance_m")),
                    bearing_deg=_number(entry.get("bearing_deg")),
                    facing_me_deg=_number(entry.get("facing_me_deg")),
                ))
            self._snapshots.append(_Snapshot(now, players, bool(message.get("gaze_valid"))))
            while self._snapshots and now - self._snapshots[0].at > SNAPSHOT_KEEP_SECONDS:
                self._snapshots.popleft()
            self._active = True
            self._last_scene_at = now

    def record_foreign(self, message: Dict[str, Any]) -> None:
        """Remember another player's sentence when it belongs to our circle."""
        speaker_id = str(message.get("speaker_id") or "")
        text = str(message.get("source_text") or "").strip()
        if not speaker_id or not text:
            return
        distance = _number(message.get("distance_m"))
        facing_me = _number(message.get("facing_me_deg"))
        to_me = (
            facing_me is not None and facing_me <= FACING_ME_DEG
            and distance is not None and distance <= TURN_MAX_DISTANCE_M
        )
        if not to_me and (distance is None or distance > CONVERSATION_RADIUS_M):
            return
        with self._lock:
            self._log.append(Utterance(
                at=self._clock(),
                speaker="other",
                text=text,
                speaker_id=speaker_id,
                name=str(message.get("speaker_name") or "").strip() or None,
                to_me=to_me,
                distance_m=distance,
            ))

    # ----- input from the local recognizer / translator -----

    def note_user_speech(self, text: str = "", is_final: bool = False) -> None:
        now = self._clock()
        with self._lock:
            if self._utterance_start is None or self._utterance_closed_at is not None:
                if is_final:
                    estimate = min(
                        FALLBACK_MAX_SECONDS,
                        ASR_LAG_SECONDS + len(text or "") * FALLBACK_SECONDS_PER_CHAR,
                    )
                    self._utterance_start = now - estimate
                else:
                    self._utterance_start = now - ASR_LAG_SECONDS
                self._utterance_closed_at = None
                self._current = None
            if is_final:
                self._utterance_closed_at = now

    def record_own(self, source_text: str, translated_text: str = "") -> None:
        source = (source_text or "").strip()
        if not source:
            return
        now = self._clock()
        with self._lock:
            if not self.is_active(now):
                return
            for entry in reversed(self._log):
                if entry.speaker == "me" and entry.text == source and now - entry.at <= OWN_DUPLICATE_SECONDS:
                    return
            current = self._current
            self._log.append(Utterance(
                at=now,
                speaker="me",
                text=source,
                translation=(translated_text or "").strip(),
                addressee=(
                    None if current is None
                    else ("group" if current.kind == "group" else current.name)
                ),
                addressee_id=None if current is None else current.speaker_id,
            ))
            self._utterance_start = None
            self._utterance_closed_at = None

    # ----- state -----

    def is_active(self, now: Optional[float] = None) -> bool:
        now = self._clock() if now is None else now
        try:
            enabled = bool(self._enabled_provider())
        except Exception:
            enabled = False
        return enabled and self._active and now - self._last_scene_at <= SCENE_STALE_SECONDS

    def reset(self) -> None:
        with self._lock:
            self._snapshots.clear()
            self._log.clear()
            self._active = False
            self._utterance_start = None
            self._utterance_closed_at = None
            self._current = None
            self._pose = {}
            self._last_inference = None

    # ----- inference -----

    def _window(self, now: float) -> tuple[float, float]:
        start = self._utterance_start
        end = self._utterance_closed_at or now
        if start is None:
            start = now - ASR_LAG_SECONDS - 2.0
        return start, end

    def _latest(self) -> Optional[_Snapshot]:
        return self._snapshots[-1] if self._snapshots else None

    def _window_snapshots(self, start: float, end: float) -> List[_Snapshot]:
        snapshots = [s for s in self._snapshots if start <= s.at <= end]
        if not snapshots:
            # The scene is sent every 0.5-2 s; fall back to the one in force.
            earlier = [s for s in self._snapshots if s.at <= end]
            if earlier:
                snapshots = [earlier[-1]]
        return snapshots

    def _vocative(self, text: str, players: List[ScenePlayer]) -> Optional[ScenePlayer]:
        lowered = (text or "").lower()
        matched: Dict[str, ScenePlayer] = {}
        for player in players:
            if any(_contains_name(lowered, variant) for variant in name_variants(player.name)):
                matched[player.speaker_id] = player
        return next(iter(matched.values())) if len(matched) == 1 else None

    @staticmethod
    def _facing_dwell(snapshots: List[_Snapshot]) -> tuple[Optional[ScenePlayer], float]:
        counts: Dict[str, int] = {}
        latest: Dict[str, ScenePlayer] = {}
        samples = 0
        for snapshot in snapshots:
            if not snapshot.gaze_valid:
                continue
            samples += 1
            best = None
            for player in snapshot.players:
                if (
                    player.bearing_deg is None or player.distance_m is None
                    or abs(player.bearing_deg) > FACING_ANGLE_DEG
                    or player.distance_m > FACING_MAX_DISTANCE_M
                ):
                    continue
                if best is None or abs(player.bearing_deg) < abs(best.bearing_deg):
                    best = player
            if best is not None:
                counts[best.speaker_id] = counts.get(best.speaker_id, 0) + 1
                latest[best.speaker_id] = best
        if not samples or not counts:
            return None, 0.0
        leader = max(counts, key=counts.get)
        return latest[leader], counts[leader] / samples

    def _turn(self, start: float) -> Optional[Utterance]:
        for entry in reversed(self._log):
            if entry.at > start:
                continue
            if start - entry.at > TURN_WINDOW_SECONDS:
                return None
            if entry.speaker == "me":
                return None
            if entry.distance_m is not None and entry.distance_m <= TURN_MAX_DISTANCE_M:
                return entry
        return None

    def _continuation(self, start: float) -> Optional[Utterance]:
        """The user's previous sentence, if it just ended and had an addressee."""
        for entry in reversed(self._log):
            if entry.at > start:
                continue
            if start - entry.at > TURN_WINDOW_SECONDS:
                return None
            if entry.speaker == "me":
                return entry if entry.addressee else None
        return None

    def infer_addressee(self, text: str, now: Optional[float] = None) -> Optional[Addressee]:
        now = self._clock() if now is None else now
        with self._lock:
            if not self.is_active(now):
                return None
            latest = self._latest()
            if latest is None:
                return None
            start, end = self._window(now)
            circle = [
                p for p in latest.players
                if p.distance_m is not None and p.distance_m <= CONVERSATION_RADIUS_M
            ]
            nearby = [p for p in circle if p.distance_m <= NEARBY_RADIUS_M]

            called = self._vocative(text, circle)
            if called is not None:
                return Addressee("person", "high", f"you called {called.name} by name",
                                 called.name, called.speaker_id)

            facing, dwell = self._facing_dwell(self._window_snapshots(start, end))
            if dwell < FACING_MIN_DWELL:
                facing = None
            turn = self._turn(start)
            turn_present = turn is not None and any(p.speaker_id == turn.speaker_id for p in circle)
            if not turn_present:
                turn = None

            if facing is not None:
                reason = f"you are facing {facing.name}, {facing.distance_m:.1f} m away"
                if turn is not None and turn.speaker_id == facing.speaker_id:
                    ago = max(0.0, start - turn.at)
                    return Addressee("person", "high",
                                     f"{reason}; {facing.name} spoke to you {ago:.0f} s earlier",
                                     facing.name, facing.speaker_id)
                confidence = "high" if dwell >= FACING_HIGH_DWELL and turn is None else "medium"
                return Addressee("person", confidence, reason, facing.name, facing.speaker_id)

            if turn is not None:
                ago = max(0.0, start - turn.at)
                name = turn.name or next(
                    (p.name for p in circle if p.speaker_id == turn.speaker_id), None)
                if turn.to_me:
                    return Addressee("person", "high",
                                     f"{name} was looking at you and spoke {ago:.0f} s earlier",
                                     name, turn.speaker_id)
                return Addressee("person", "medium", f"{name} spoke {ago:.0f} s earlier",
                                 name, turn.speaker_id)

            previous = self._continuation(start)
            if previous is not None:
                if previous.addressee == "group":
                    if len(nearby) >= 2:
                        return Addressee("group", "medium",
                                         "your previous sentence was to the group")
                elif any(p.speaker_id == previous.addressee_id for p in circle):
                    return Addressee("person", "medium",
                                     f"your previous sentence was to {previous.addressee}",
                                     previous.addressee, previous.addressee_id)

            # The only player nearby is the likely listener, unless the user is
            # known to be turned away from them.
            if len(nearby) == 1 and (
                nearby[0].bearing_deg is None
                or abs(nearby[0].bearing_deg) <= BEHIND_ANGLE_DEG
            ):
                only = nearby[0]
                return Addressee("person", "medium",
                                 f"{only.name} is the only player nearby ({only.distance_m:.1f} m)",
                                 only.name, only.speaker_id)
            if len(nearby) >= GROUP_MIN_PLAYERS:
                return Addressee("group", "medium",
                                 f"{len(nearby)} players nearby and you face none of them")
            return None

    # ----- output for the translator -----

    def _conversation(self, now: float) -> List[Dict[str, Any]]:
        lines = [
            entry for entry in self._log
            if now - entry.at <= CONVERSATION_MAX_AGE_SECONDS
        ][-CONVERSATION_MAX_LINES:]
        result = []
        for entry in lines:
            if entry.speaker == "me":
                result.append({
                    "speaker": "me",
                    "to": entry.addressee,
                    "text": entry.text,
                    "translation": entry.translation,
                })
            else:
                result.append({
                    "speaker": entry.name or "someone",
                    "to": "me" if entry.to_me else None,
                    "text": entry.text,
                })
        return result

    def scene_for_translation(self, text: str) -> Optional[Dict[str, Any]]:
        """Scene block for the LLM prompt, or None when there is no scene."""
        now = self._clock()
        with self._lock:
            if not self.is_active(now):
                return None
            addressee = self.infer_addressee(text, now)
            self._current = addressee
            self._last_inference = {
                "at": now,
                "text": text,
                "addressee": addressee.as_dict() if addressee is not None else None,
            }
            latest = self._latest()
            nearby = []
            if latest is not None:
                for player in latest.players:
                    if player.distance_m is None or player.distance_m > CONVERSATION_RADIUS_M:
                        continue
                    if addressee is not None and player.speaker_id == addressee.speaker_id:
                        continue
                    nearby.append({"name": player.name or "someone",
                                   "distance_m": round(player.distance_m, 1)})
            return {
                "addressee": addressee.as_dict() if addressee is not None else None,
                "nearby": nearby[:PROMPT_NEARBY_MAX],
                "conversation": self._conversation(now),
            }

    # ----- diagnostics (scene debug window) -----

    def debug_snapshot(self) -> Dict[str, Any]:
        """Everything the scene debug window shows, as plain JSON data."""
        now = self._clock()
        with self._lock:
            try:
                enabled = bool(self._enabled_provider())
            except Exception:
                enabled = False
            latest = self._latest()
            speaking = self._utterance_start is not None and self._utterance_closed_at is None
            start, end = self._window(now)
            window = self._window_snapshots(start, end) if speaking else ([latest] if latest else [])
            leader, dwell = self._facing_dwell(window)
            if leader is not None and dwell < FACING_MIN_DWELL:
                leader = None

            last_spoke: Dict[str, float] = {}
            for entry in self._log:
                if entry.speaker == "other" and entry.speaker_id:
                    last_spoke[entry.speaker_id] = entry.at

            players = []
            for player in (latest.players if latest else []):
                in_cone = (
                    player.bearing_deg is not None and player.distance_m is not None
                    and abs(player.bearing_deg) <= FACING_ANGLE_DEG
                    and player.distance_m <= FACING_MAX_DISTANCE_M
                )
                spoke = last_spoke.get(player.speaker_id)
                players.append({
                    "speaker_id": player.speaker_id,
                    "name": player.name,
                    "distance_m": player.distance_m,
                    "bearing_deg": player.bearing_deg,
                    "facing_me_deg": player.facing_me_deg,
                    "in_cone": in_cone,
                    "looking_at_me": (
                        player.facing_me_deg is not None and player.facing_me_deg <= FACING_ME_DEG
                    ),
                    "spoke_ago_s": None if spoke is None else round(now - spoke, 1),
                })

            live = self.infer_addressee("", now) if self.is_active(now) else None
            last = None
            if self._last_inference is not None:
                last = dict(self._last_inference)
                last["ago_s"] = round(now - last.pop("at"), 1)

            recent = []
            for entry in list(self._log)[-4:]:
                recent.append({
                    "speaker": "me" if entry.speaker == "me" else (entry.name or "someone"),
                    "to": entry.addressee if entry.speaker == "me" else ("me" if entry.to_me else None),
                    "text": entry.text,
                    "ago_s": round(now - entry.at, 1),
                })

            return {
                "enabled": enabled,
                "active": self.is_active(now),
                "connected": self._active,
                "scene_age_s": round(now - self._last_scene_at, 1) if self._last_scene_at else None,
                "gaze_valid": bool(latest and latest.gaze_valid),
                "pose": dict(self._pose),
                "speaking": speaking,
                "facing": {
                    "name": leader.name if leader else None,
                    "speaker_id": leader.speaker_id if leader else None,
                    "dwell": round(dwell, 2),
                },
                "players": players,
                "live": live.as_dict() if live is not None else None,
                "last": last,
                "recent": recent,
                "thresholds": {
                    "facing_angle_deg": FACING_ANGLE_DEG,
                    "facing_max_distance_m": FACING_MAX_DISTANCE_M,
                    "nearby_radius_m": NEARBY_RADIUS_M,
                    "conversation_radius_m": CONVERSATION_RADIUS_M,
                },
            }


def _config_enabled() -> bool:
    try:
        import config
    except Exception:
        return True
    return bool(getattr(config, "VRCHAT_SCENE_CONTEXT_ENABLED", True))


_tracker = SceneTracker(enabled_provider=_config_enabled)


def get_scene_tracker() -> SceneTracker:
    return _tracker
