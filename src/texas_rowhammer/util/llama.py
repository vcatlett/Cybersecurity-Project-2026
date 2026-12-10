import re
import shutil
from pathlib import Path

SPLIT_RE = re.compile(r"-(\d{5})-of-\d{5}\.gguf$", re.IGNORECASE)


def default_llama_cli() -> str:
    return shutil.which("llama-cli") or ""


def is_listable_model(p: Path) -> bool:
    name = p.name.lower()
    if "mmproj" in name:
        return False
    m = SPLIT_RE.search(name)
    return not m or m.group(1) == "00001"