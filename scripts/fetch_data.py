"""下載 configs/sources.yaml 登錄的資料，驗證 lock，並可建立 data/curated。

用法：
    uv run python scripts/fetch_data.py                 # 全部下載
    uv run python scripts/fetch_data.py --only ris_odrp014 --only dgbas_emp_age
    uv run python scripts/fetch_data.py --skip-large    # 略過 > 500 MB 的來源
    uv run python scripts/fetch_data.py --verify        # 只驗證本機檔案與 lock
    uv run python scripts/fetch_data.py --curate        # 下載後建立邊際分布表
"""

from __future__ import annotations

import argparse
import sys

from ingest.marginals import build_curated
from ingest.sources import (
    LARGE_MB,
    LOCK_PATH,
    RAW_DIR,
    ROOT,
    VerificationError,
    fetch_source,
    load_lock,
    load_sources,
    make_session,
    save_lock,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", action="append", default=[], metavar="ID")
    parser.add_argument("--skip-large", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--curate", action="store_true")
    args = parser.parse_args(argv)

    sources = load_sources()
    known = {s.id for s in sources}
    unknown = set(args.only) - known
    if unknown:
        parser.error(f"未知的 id：{sorted(unknown)}")
    if args.only:
        sources = [s for s in sources if s.id in args.only]
    if args.skip_large:
        sources = [s for s in sources if s.approx_size_mb <= LARGE_MB]

    lock = load_lock()
    session = make_session()
    failed = 0
    for src in sources:
        try:
            status = fetch_source(src, lock, RAW_DIR, verify_only=args.verify, session=session)
        except VerificationError as e:
            print(f"[FAIL] {e}", file=sys.stderr)
            failed += 1
            continue
        except Exception as e:  # 單一來源失敗不影響其他來源
            print(f"[ERROR] {src.id}: {type(e).__name__}: {e}", file=sys.stderr)
            failed += 1
            continue
        print(f"[{status}] {src.id}")
        if not args.verify:
            save_lock(lock)

    if args.curate and not failed:
        build_curated(RAW_DIR, ROOT / "data" / "curated", lock)
        print("[curated] data/curated")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
