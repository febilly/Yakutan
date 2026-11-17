import asyncio
import json
import os
import sys
import time
import logging
import tempfile
import atexit
from enum import Enum
from dataclasses import dataclass, asdict, field
from typing import Optional, Tuple, Dict, Any, List, Union

DEFAULT_PORT_RANGE = range(17353, 17364)
DISCOVERY_FILE_NAME = "vrchat_bridge_discovery.json"

class MessageType(str, Enum):
    YAKUTAN_MESSAGE = "YAKUTAN_MESSAGE"
    FOREIGN_SPEECH = "FOREIGN_SPEECH"
    HEARTBEAT = "HEARTBEAT"
    OSC_STATE = "OSC_STATE"
    SCENE_STATE = "SCENE_STATE"

@dataclass
class YakutanMessage:
    text: str
    ongoing: bool = False
    type: MessageType = MessageType.YAKUTAN_MESSAGE

@dataclass
class ForeignSpeech:
    """A finished sentence spoken by someone other than the local user.

    The speaker/geometry fields are only filled by per-player capture; older
    peers ignore them. ``bearing_deg`` is the signed angle from the local
    gaze to the speaker (0 = straight ahead), ``facing_me_deg`` the angle
    between the speaker's gaze and the direction to the local player, and
    ``timestamp`` is wall-clock ``time.time()`` when the sentence ended.
    """
    source_text: str
    detected_language: Optional[str] = None
    speaker_id: Optional[str] = None
    speaker_name: Optional[str] = None
    distance_m: Optional[float] = None
    bearing_deg: Optional[float] = None
    facing_me_deg: Optional[float] = None
    timestamp: Optional[float] = None
    type: MessageType = MessageType.FOREIGN_SPEECH

@dataclass
class ScenePlayer:
    speaker_id: str
    name: Optional[str] = None
    distance_m: Optional[float] = None
    bearing_deg: Optional[float] = None
    facing_me_deg: Optional[float] = None
    speaking: bool = False

@dataclass
class SceneState:
    """Players near the local user, sent while per-player capture runs.

    ``active`` is False once capture stops, so the peer can drop the scene
    immediately instead of waiting for it to go stale.
    """
    players: List[Dict[str, Any]] = field(default_factory=list)
    active: bool = True
    gaze_valid: bool = False
    timestamp: float = 0.0
    # Local player's world yaw (body/root), head yaw relative to the body and
    # the resulting gaze yaw, in degrees; for diagnostics only.
    local_yaw: Optional[float] = None
    local_head_yaw: Optional[float] = None
    local_gaze_yaw: Optional[float] = None
    type: MessageType = MessageType.SCENE_STATE

@dataclass
class Heartbeat:
    type: MessageType = MessageType.HEARTBEAT

@dataclass
class OscState:
    enabled: bool = False
    type: MessageType = MessageType.OSC_STATE

def serialize_message(message: Union[YakutanMessage, ForeignSpeech, Heartbeat, OscState, SceneState]) -> str:
    data = asdict(message)
    if isinstance(data['type'], MessageType):
        data['type'] = data['type'].value
    return json.dumps(data) + "\n"

def deserialize_message(line: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None

def get_discovery_path() -> str:
    if sys.platform == "win32":
        temp_dir = os.environ.get("TEMP", os.environ.get("TMP", tempfile.gettempdir()))
    else:
        temp_dir = "/tmp"
    return os.path.join(temp_dir, DISCOVERY_FILE_NAME)

def _write_discovery_file(path: str, host: str, port: int):
    try:
        data = {
            "host": host,
            "port": port,
            "pid": os.getpid(),
            "timestamp": time.time()
        }
        with open(path, "w") as f:
            json.dump(data, f)
    except Exception as e:
        logging.error(f"Failed to write discovery file: {e}")

def _cleanup_discovery_file(path: str):
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
                if data.get("pid") == os.getpid():
                    os.remove(path)
        except Exception:
            pass

async def _dummy_client_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    """Placeholder client handler - actual handling is done by the caller."""
    pass

async def start_bridge_server(
    host: str,
    port_range: range = DEFAULT_PORT_RANGE,
    client_handler=None,
):
    handler = client_handler if client_handler is not None else _dummy_client_handler
    for port in port_range:
        try:
            server = await asyncio.start_server(handler, host, port)
            return server, port
        except OSError:
            continue
    raise OSError(f"Could not bind to any port in range {port_range}")

async def discover_peer(discovery_file: str, timeout: float = 30.0) -> Optional[int]:
    if not os.path.exists(discovery_file):
        return None
    try:
        with open(discovery_file, "r") as f:
            data = json.load(f)
        
        # Skip timestamp expiration check - rely on PID liveness
        # if time.time() - data.get("timestamp", 0) > timeout:
        #     return None
            
        pid = data.get("pid")
        if pid:
            if sys.platform == "win32":
                import ctypes
                # The limited right is granted on elevated processes too; the
                # subtitle app runs as admin for VRChat packet capture, and
                # PROCESS_QUERY_INFORMATION (0x0400) is denied there.
                PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                handle = ctypes.windll.kernel32.OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION, False, pid
                )
                if handle == 0:
                    return None
                ctypes.windll.kernel32.CloseHandle(handle)
            else:
                try:
                    os.kill(pid, 0)
                except OSError:
                    return None
                    
        return data.get("port")
    except Exception:
        return None

async def start_server_with_discovery(
    host: str,
    port_range: range = DEFAULT_PORT_RANGE,
    discovery_file: Optional[str] = None,
    client_handler=None,
):
    if discovery_file is None:
        discovery_file = get_discovery_path()

    server, port = await start_bridge_server(host, port_range, client_handler)
    _write_discovery_file(discovery_file, host, port)

    atexit.register(_cleanup_discovery_file, discovery_file)

    return server, port

async def connect_bridge_client(host: str, port: int) -> Tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    return await asyncio.open_connection(host, port)

async def wait_and_connect(host: str, discovery_file: Optional[str] = None):
    if discovery_file is None:
        discovery_file = get_discovery_path()
        
    backoff = 1.0
    while True:
        port = await discover_peer(discovery_file)
        if port:
            try:
                reader, writer = await connect_bridge_client(host, port)
                return reader, writer
            except Exception:
                pass
        
        await asyncio.sleep(min(backoff, 30.0))
        if port:
            backoff *= 2
        else:
            backoff = 3.0
