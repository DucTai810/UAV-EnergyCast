"""Put UAV-EnergyCast/src, scripts/v5 and scripts/v6 on sys.path for final-phase scripts (earlier helpers are imported, not copied)."""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
for p in (PROJECT / "src", PROJECT / "scripts" / "v5", PROJECT / "scripts" / "v6"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
