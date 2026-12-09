"""Put UAV-EnergyCast/src and scripts/v5 on sys.path for V6 scripts (V5 helpers are imported, not copied)."""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
for p in (PROJECT / "src", PROJECT / "scripts" / "v5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
