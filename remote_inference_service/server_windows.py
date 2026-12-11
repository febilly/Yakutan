#!/usr/bin/env python3
"""Windows entry point for the shared Yakutan v2 inference service."""
import asyncio
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from remote_inference_service.server import main

if __name__ == "__main__":
    asyncio.run(main())
