"""Put UAV-EnergyCast/src and the earlier script folders on sys.path for Smart City scripts (earlier code is imported, not copied)."""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
for p in (PROJECT / "src", PROJECT / "scripts" / "v5", PROJECT / "scripts" / "v6", PROJECT / "scripts" / "final"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
