"""Command-line interface for the SEC 10-K Itemization pipeline.

Commands
--------
  sec10k extract   -- Run extraction on a directory of filings
  sec10k evaluate  -- Evaluate predictions against ground truth
  sec10k audit     -- Audit the dataset for quality issues
  sec10k inspect   -- Inspect a single filing interactively

Examples
--------
  sec10k extract --filings data/filings --output outputs/predictions --version v1
  sec10k evaluate --predictions outputs/predictions/v1 --references data/references
  sec10k audit --filings data/filings --references data/references
  sec10k inspect data/filings/0000004281-20-000038.txt
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import print as rprint

app = typer.Typer(
    name="sec10k",
    help="SEC 10-K section extraction pipeline.",
    add_completion=False,
)
console = Console()


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------

@app.command()
def extract(
    filings: Path = typer.Option(..., "--filings", "-f", help="Directory of EDGAR .txt filings"),
    output: Path = typer.Option(Path("outputs/predictions"), "--output", "-o"),
    version: str = typer.Option("v1", "--version", "-v", help="v1 | v2 | v3"),
    workers: int = typer.Option(1, "--workers", "-w", help="Parallel workers"),
    limit: Optional[int] = typer.Option(None, "--limit", "-n", help="Process only first N filings"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to canonical_items.yaml"),
):
    """Extract 10-K sections from all filings in FILINGS directory."""
    from .pipeline import run_pipeline

    if not filings.is_dir():
        console.print(f"[red]Error:[/red] {filings} is not a directory")
        raise typer.Exit(1)

    console.print(f"[bold]SEC 10-K Itemization[/bold] — version [cyan]{version}[/cyan]")
    console.print(f"Input:  {filings}")
    console.print(f"Output: {output / version}\n")

    summary = run_pipeline(
        filings_dir=filings,
        output_dir=output,
        version=version,
        config_path=config,
        workers=workers,
        limit=limit,
    )

    console.print(f"\n[green]Done.[/green] {summary['ok']}/{summary['total']} succeeded "
                  f"in {summary['elapsed_s']}s")
    if summary["failed"] > 0:
        console.print(f"[yellow]{summary['failed']} failed[/yellow] — check logs")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

@app.command()
def evaluate(
    predictions: Path = typer.Option(..., "--predictions", "-p"),
    references: Path = typer.Option(..., "--references", "-r"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Save metrics JSON here"),
    per_item: bool = typer.Option(False, "--per-item", help="Show per-item breakdown"),
):
    """Evaluate predictions against ground truth references."""
    from evaluation.evaluate import run_evaluation

    if not predictions.is_dir():
        console.print(f"[red]{predictions} is not a directory[/red]")
        raise typer.Exit(1)

    metrics = run_evaluation(predictions, references, per_item=per_item)

    # Print summary table
    table = Table(title="Evaluation Results", show_header=True)
    table.add_column("Metric", style="bold")
    table.add_column("Score", justify="right")
    for k, v in metrics["summary"].items():
        table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(table)

    if per_item and "per_item" in metrics:
        pi_table = Table(title="Per-Item F1", show_header=True)
        pi_table.add_column("Item")
        pi_table.add_column("Coverage", justify="right")
        pi_table.add_column("Token F1", justify="right")
        for item, vals in sorted(metrics["per_item"].items()):
            pi_table.add_row(item, f"{vals['coverage']:.2f}", f"{vals['token_f1']:.4f}")
        console.print(pi_table)

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        console.print(f"Saved to {output}")


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------

@app.command()
def audit(
    filings: Path = typer.Option(..., "--filings", "-f"),
    references: Optional[Path] = typer.Option(None, "--references", "-r"),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
):
    """Audit the dataset: format detection, GT completeness, alignment checks."""
    from evaluation.dataset_audit import run_audit

    report = run_audit(filings, references)

    table = Table(title="Dataset Audit", show_header=True)
    table.add_column("Check")
    table.add_column("Value", justify="right")
    for k, v in report.items():
        table.add_row(str(k), str(v))
    console.print(table)

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"Saved to {output}")


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------

@app.command()
def inspect(
    filing: Path = typer.Argument(..., help="Path to a single .txt filing"),
    version: str = typer.Option("v1", "--version", "-v"),
    show_html: bool = typer.Option(False, "--html", help="Print extracted HTML"),
):
    """Inspect extraction result for a single filing."""
    from .extractor import extract_filing

    console.print(f"Processing [bold]{filing.name}[/bold] with {version}...")
    result = extract_filing(filing)
    if result is None:
        console.print("[red]No 10-K document found.[/red]")
        raise typer.Exit(1)

    console.print(f"\nAccession: [cyan]{result.accession}[/cyan]")
    console.print(f"Items found: [green]{len(result.sections)}[/green]")
    if result.warnings:
        console.print(f"Warnings: [yellow]{result.warnings}[/yellow]")

    table = Table(title="Extracted Sections")
    table.add_column("Item", style="bold cyan")
    table.add_column("Anchor ID")
    table.add_column("Position", justify="right")
    table.add_column("HTML chars", justify="right")
    table.add_column("Source")

    for item_name, anchor_id, pos in result.structure.items:
        html_len = len(result.sections.get(item_name, ""))
        # Find source from structure metadata
        table.add_row(item_name, anchor_id[:20] + "...", str(pos), str(html_len), "")
    console.print(table)

    if show_html:
        for item_name, html in result.sections.items():
            console.rule(f"[bold]{item_name}[/bold]")
            console.print(html[:2000])


if __name__ == "__main__":
    app()
