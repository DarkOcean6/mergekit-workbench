import os
import tempfile
from pathlib import Path

STATE = Path(os.getenv("XDG_STATE_HOME", Path.home()/".local/state"))/"mergekit-workbench"


def remember(model):
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=STATE, delete=False) as f:
        f.write(str(model.resolve()))
    os.replace(f.name, STATE/"last")


def last():
    return Path((STATE/"last").read_text())
