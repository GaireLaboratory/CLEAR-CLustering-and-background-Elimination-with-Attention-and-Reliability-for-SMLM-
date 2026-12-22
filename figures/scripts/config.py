import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8")
DATA = os.environ.get("BGAT_DATA", os.path.join(ROOT, "data"))
RESULTS = os.environ.get("BGAT_RESULTS", os.path.join(ROOT, "results"))
WEIGHTS = os.path.join(ROOT, "bgat.pth")
