"""Pipeline runner: process a directory of filings and write predictions.

Usage:
    from itemization.pipeline import run_pipeline
    run_pipeline(filings_dir, output_dir, version="v1")
    run_pipeline(filings_dir, output_dir, version="v2")

The pipeline is intentionally stateless: each filing is processed
independently so failures are isolated.
"""
from __future__ import annotations
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from .extractor import extract_filing
from .serializer import write_result
from .models import ExtractionResult

log = logging.getLogger(__name__)


def _process_one(args: tuple[Path, Path, Optional[Path], str]) -> tuple[str, bool, str, float]:
    """Worker function (must be top-level for multiprocessing pickling)."""
    filing_path, output_dir, config_path, version = args
    t0 = time.perf_counter()
    try:
        if version == "v2":
            from .v2_extractor import extract_filing_v2
            result = extract_filing_v2(filing_path, config_path=config_path)
        elif version == "v3":
            from .v3_extractor import extract_filing_v3
            result = extract_filing_v3(filing_path, config_path=config_path)
        else:
            result = extract_filing(filing_path, config_path=config_path)
        elapsed = round(time.perf_counter() - t0, 3)
        if result is None:
            return filing_path.stem, False, "no_10k_document", elapsed
        write_result(result, output_dir, version=version, latency_s=elapsed)
        status = "ok" if result.sections else "empty"
        return filing_path.stem, True, status, elapsed
    except Exception as exc:  # noqa: BLE001
        elapsed = round(time.perf_counter() - t0, 3)
        log.exception("Error processing %s", filing_path.name)
        return filing_path.stem, False, str(exc), elapsed


def run_pipeline(
    filings_dir: Path,
    output_dir: Path,
    version: str = "v1",
    config_path: Optional[Path] = None,
    workers: int = 1,
    limit: Optional[int] = None,
) -> dict:
    """Process all .txt filings in filings_dir and write JSON predictions.

    Returns a summary dict with counts and per-filing statuses.
    """
    filings = sorted(filings_dir.glob("*.txt"))
    if limit:
        filings = filings[:limit]

    output_dir = output_dir / version
    output_dir.mkdir(parents=True, exist_ok=True)

    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "configs" / "canonical_items.yaml"

    summary = {"total": len(filings), "ok": 0, "failed": 0, "statuses": {}, "latencies": {}}
    t0 = time.time()

    args_list = [(f, output_dir, config_path, version) for f in filings]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task(f"[cyan]Extracting ({version})", total=len(filings))

        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_process_one, a): a[0] for a in args_list}
                for fut in as_completed(futures):
                    accession, ok, status, latency = fut.result()
                    summary["ok" if ok else "failed"] += 1
                    summary["statuses"][accession] = status
                    summary["latencies"][accession] = latency
                    progress.advance(task)
        else:
            for args in args_list:
                accession, ok, status, latency = _process_one(args)
                summary["ok" if ok else "failed"] += 1
                summary["statuses"][accession] = status
                summary["latencies"][accession] = latency
                progress.advance(task)

    summary["elapsed_s"] = round(time.time() - t0, 2)
    latencies = list(summary["latencies"].values())
    if latencies:
        import statistics
        summary["latency_median_s"] = round(statistics.median(latencies), 3)
        summary["latency_p95_s"] = round(sorted(latencies)[int(len(latencies) * 0.95)], 3)
    return summary
