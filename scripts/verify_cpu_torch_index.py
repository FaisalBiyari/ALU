#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the reviewed CPU-only wheel digest to the official index before install."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen
import re

INDEX = "https://download.pytorch.org/whl/cpu/torch/"
FILENAME = "torch-2.13.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl"
LIMIT = 8 * 1024 * 1024


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.matches = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        for key, value in attrs:
            if key != "href" or not value:
                continue
            url = urlsplit(value)
            if unquote(url.path.rsplit("/", 1)[-1]) == FILENAME:
                if url.scheme != "https" or url.hostname not in {
                    "download.pytorch.org", "download-r2.pytorch.org"
                } or url.username or url.password or url.port not in (None, 443):
                    raise ValueError("unexpected CPU wheel publisher")
                self.matches.append(url.fragment)


def verify(page, expected):
    links = Links()
    links.feed(page)
    if links.matches != ["sha256=" + expected]:
        raise ValueError("missing, ambiguous or changed official CPU wheel digest")


if __name__ == "__main__":
    lock = Path(__file__).resolve().parents[1] / "ci/cpu-torch-requirements.txt"
    rows = [line for line in lock.read_text().splitlines() if line and not line.startswith("#")]
    if len(rows) != 1:
        raise ValueError("unexpected CPU torch lock inventory")
    match = re.fullmatch(r"torch==2\.13\.0\+cpu --hash=sha256:([a-f0-9]{64})", rows[0])
    if not match:
        raise ValueError("unexpected CPU torch lock syntax")
    with urlopen(INDEX, timeout=30) as response:
        if response.geturl() != INDEX or response.status != 200:
            raise ValueError("unexpected publisher index response")
        raw = response.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("publisher index exceeds bound")
    verify(raw.decode(), match[1])
    print("Official PyTorch CPU wheel index digest matches the reviewed pin.")
