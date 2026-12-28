"""Reference token counts. No model weights, dynamic tokenizer code or provider keys."""

from __future__ import annotations

import hashlib
import os
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .reference import file_sha256

REVISION = "d149729398750b98c0af14eb82c78cfe92750796"
BASE = f"https://huggingface.co/Qwen/Qwen2.5-7B/resolve/{REVISION}"
PINS = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
    "config.json": "267ce68584c5f24c3b267d934db2de68dd21d1ca677fb78ed809eb60067f7642",
}


def resources(folder: Path, *, fetch: bool = False) -> dict:
    if fetch:
        folder.mkdir(parents=True, exist_ok=True)
    for name, digest in PINS.items():
        path = folder / name
        if not path.exists() and fetch:
            with urlopen(f"{BASE}/{name}", timeout=90) as src:
                content = src.read(8 * 1024**2 + 1)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Unexpected content for {name}")
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                tmp.write(content)
            try:
                # Publish only verified files, without overwriting another concurrent fetch.
                with suppress(FileExistsError):
                    os.link(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        if path.is_symlink() or not path.is_file() or file_sha256(path) != digest:
            raise ValueError(
                f"Missing or mismatched {name}. Use a clean directory and masworld tokenizer fetch --dir {folder}"
            )
    return {"revision": REVISION, "files": PINS.copy()}


class Counter:
    def __init__(self, folder: Path):
        self.receipt = resources(folder)
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install the reference extra with python -m pip install -e '.[reference]'"
            ) from exc
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def __call__(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)
