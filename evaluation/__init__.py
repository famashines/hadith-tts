import os
from pathlib import Path

if not (Path(__file__).resolve().parent.parent / "data" / "hadith").exists():
    os.environ.setdefault("HADITH_TTS_DATA", str(Path.home() / ".cache" / "hadith-tts" / "hadith"))
