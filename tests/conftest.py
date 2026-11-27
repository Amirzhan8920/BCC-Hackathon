import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
EXAMPLE_MD = ROOT / "examples" / "requirements.md"
EXAMPLE_PDF = ROOT / "examples" / "requirements.pdf"
