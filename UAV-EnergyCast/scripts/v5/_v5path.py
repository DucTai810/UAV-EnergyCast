"""Put UAV-EnergyCast/src on sys.path for V5 scripts (mirrors scripts/_bootstrap.py)."""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))
