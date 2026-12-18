"""Slow V3 runner: one filing at a time, 1-second pause between each.

Skips filings whose output JSON already exists (safe to resume).
Loads .env automatically for ANTHROPIC_API_KEY.

Usage:
    uv run python run_v3_slow.py --folder 1   # folder_1
    uv run python run_v3_slow.py --folder 2   # folder_2
    uv run python run_v3_slow.py --folder 3   # folder_3
    uv run python run_v3_slow.py --folder 1 --delay 2.0   # 2-second pause
"""
from __future__ import annotations
import argparse
import os
import time
from pathlib import Path
from dotenv import load_dotenv

# Load .env so ANTHROPIC_API_KEY is available to the LLM client
load_dotenv(Path(__file__).parent / ".env")

BASE = Path(__file__).parent
STAGE2 = Path("/Users/yuqingwu/Documents/CS/wrds/stage2")

FOLDER_MAP = {
    1: (STAGE2 / "folder_1", BASE / "outputs/predictions/v3_live_folder1"),
    2: (STAGE2 / "folder_2", BASE / "outputs/predictions/v3_live_folder2"),
    3: (STAGE2 / "folder_3", BASE / "outputs/predictions/v3_live_folder3"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Seconds to sleep between filings (default: 1.0)")
    args = parser.parse_args()

    filings_dir, out_dir = FOLDER_MAP[args.folder]
    out_dir.mkdir(parents=True, exist_ok=True)

    if not filings_dir.exists():
        print(f"ERROR: filings dir not found: {filings_dir}")
        return

    filings = sorted(filings_dir.glob("*.txt"))
    total = len(filings)
    print(f"Folder {args.folder}: {total} filings → {out_dir}")
    print(f"Delay between filings: {args.delay}s\n")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("WARNING: ANTHROPIC_API_KEY not set — V3 will fall back to V2 behaviour")

    # Lazy import after env is set
    from src.itemization.v3_extractor import extract_filing_v3
    from src.itemization.serializer import write_result

    config_path = BASE / "configs" / "canonical_items.yaml"
    done = skipped = failed = 0

    for i, filing_path in enumerate(filings, 1):
        out_file = out_dir / f"{filing_path.stem}.json"
        if out_file.exists():
            skipped += 1
            print(f"[{i}/{total}] SKIP (exists): {filing_path.name}")
            continue

        t0 = time.perf_counter()
        try:
            result = extract_filing_v3(filing_path, config_path=config_path)
            elapsed = round(time.perf_counter() - t0, 2)
            if result is None:
                failed += 1
                print(f"[{i}/{total}] FAIL (no_10k): {filing_path.name}  {elapsed}s")
            else:
                write_result(result, out_dir, version="v3", latency_s=elapsed)
                n_items = len(result.sections)
                print(f"[{i}/{total}] OK  {n_items:2d} items  {elapsed}s  {filing_path.name}")
                done += 1
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            failed += 1
            print(f"[{i}/{total}] ERROR: {filing_path.name}  {elapsed}s  — {exc}")

        if i < total:
            time.sleep(args.delay)

    print(f"\nDone. {done} extracted, {skipped} skipped, {failed} failed.")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
