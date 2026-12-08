#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify actual LDS host import in the prepared target SDK environment."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alu_deploy import check_target, sdk_env, require_isolated_runner, require
from lds_host import verify_imported_candidate
import os


def main():
    require_isolated_runner()
    check_target()
    require(os.getenv("LD_LIBRARY_PATH") == sdk_env()["LD_LIBRARY_PATH"],
            "prepare TheRock SDK loader environment before Python startup")
    print(json.dumps(verify_imported_candidate(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
