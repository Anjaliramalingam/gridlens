"""
Click CLI for GridLens.

Commands:
    gridlens generate   — generate a dataset
    gridlens render     — render images for a dataset
    gridlens evaluate   — run LLM evaluation
    gridlens score      — compute aggregate metrics from results
    gridlens info       — print dataset statistics
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
@click.version_option()
def main() -> None:
    """GridLens — visual circuit reasoning benchmark."""
    from dotenv import load_dotenv

    load_dotenv()


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------

@main.command()
@click.option("--n", default=100, show_default=True, help="Number of tasks to generate.")
@click.option("--seed", default=42, show_default=True, help="Random seed.")
@click.option("--out", default="data/circuits.jsonl", show_default=True, help="Output JSONL path.")
@click.option("--n-nodes", default=6, show_default=True, help="Nodes per circuit.")
@click.option("--n-edges", default=8, show_default=True, help="Edges per circuit.")
@click.option("--tasks-per-circuit", default=2, show_default=True)
def generate(n: int, seed: int, out: str, n_nodes: int, n_edges: int, tasks_per_circuit: int) -> None:
    """Generate a task dataset and write to JSONL."""
    from gridlens.tasks.generator import generate_dataset

    console.print(f"[bold]Generating {n} tasks[/bold] → [cyan]{out}[/cyan]")

    manifest = generate_dataset(
        n=n,
        output_path=out,
        seed=seed,
        n_nodes=n_nodes,
        n_edges=n_edges,
        tasks_per_circuit=tasks_per_circuit,
    )

    console.print(f"[green]✓ Done.[/green] {manifest.n_tasks} tasks written.")
    for tt, count in manifest.task_type_counts.items():
        console.print(f"  {tt}: {count}")


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------

@main.command()
@click.option("--dataset", required=True, help="Path to tasks JSONL.")
@click.option("--out", default="data/images", show_default=True, help="Output image directory.")
@click.option(
    "--style",
    multiple=True,
    default=["clean"],
    show_default=True,
    help="Styles to render (repeatable). Options: clean printed handdrawn scanned",
)
@click.option("--scale", default=1.5, show_default=True, help="Image scale factor.")
def render(dataset: str, out: str, style: tuple[str, ...], scale: float) -> None:
    """Render circuit images for each task in the dataset."""
    from tqdm import tqdm

    from gridlens.renderer.pipeline import render_task
    from gridlens.tasks.store import TaskStore

    store = TaskStore(dataset)
    tasks = store.all()
    output_dir = Path(out)

    console.print(f"[bold]Rendering {len(tasks)} tasks[/bold] in styles: {list(style)}")

    for task in tqdm(tasks, desc="Rendering"):
        records = render_task(task, output_dir, styles=list(style), scale=scale)
        task.images.extend(records)
        # Note: images are not written back to the JSONL here (render is idempotent)

    console.print(f"[green]✓ Images written to[/green] [cyan]{out}[/cyan]")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

@main.command()
@click.option("--dataset", required=True, help="Path to tasks JSONL.")
@click.option("--model", required=True, help="Model ID, e.g. gemini-3.8-flash, claude-opus-4-5, gpt-4o")
@click.option("--out", default="results", show_default=True, help="Output directory for results.")
@click.option("--image-dir", default="data/images", show_default=True)
@click.option(
    "--style",
    multiple=True,
    default=["clean"],
    show_default=True,
    help="Image style(s) to evaluate (repeatable, or 'all').",
)
@click.option("--concurrency", default=5, show_default=True)
@click.option("--rpm", default=None, type=float, help="Max requests per minute (e.g. 4 for Gemini Free Tier).")
@click.option("--limit", default=None, type=int, help="Limit to N tasks (for testing).")
@click.option("--resume/--no-resume", default=True, show_default=True, help="Skip already-succeeded tasks and retry failed ones.")
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite existing results file.")
def evaluate(
    dataset: str,
    model: str,
    out: str,
    image_dir: str,
    style: tuple[str, ...],
    concurrency: int,
    rpm: float | None,
    limit: int | None,
    resume: bool,
    overwrite: bool,
) -> None:
    """Run LLM evaluation on a task dataset."""
    from gridlens.eval.runner import get_adapter, run_evaluation

    styles = ["clean", "printed", "handdrawn", "scanned"] if "all" in style else list(style)
    adapter = get_adapter(model)
    safe_model = model.replace("/", "_")
    result_path = Path(out) / f"{safe_model}.jsonl"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold]Evaluating[/bold] {model} on {dataset} (styles={styles})")

    metrics = asyncio.run(
        run_evaluation(
            dataset_path=dataset,
            adapter=adapter,
            output_path=result_path,
            image_dir=image_dir,
            styles=styles,
            max_concurrency=concurrency,
            limit=limit,
            resume=resume,
            overwrite=overwrite,
            rpm=rpm,
        )
    )

    console.print(f"\n[green]✓ Results written to[/green] [cyan]{result_path}[/cyan]")
    table = Table(title="Evaluation metrics")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for k, v in metrics.items():
        table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(table)


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

@main.command()
@click.option("--results", required=True, help="Path to results JSONL.")
@click.option("--dataset", default=None, help="Optional dataset JSONL for per-task-type breakdown.")
def score(results: str, dataset: str | None) -> None:
    """Compute and display aggregate scores from a results file."""
    from gridlens.tasks.store import ResultStore, TaskStore

    store = ResultStore(results)
    answers = store.all()

    if not answers:
        console.print("[red]No results found.[/red]")
        return

    em_values = [a.exact_match for a in answers if a.exact_match is not None]
    valid_answers = [a for a in answers if a.error is None and a.exact_match is not None]
    f1_values = [a.set_f1 for a in answers if a.set_f1 is not None]
    latencies = [a.latency_s for a in answers if a.latency_s is not None]
    errors = [a for a in answers if a.error]

    table = Table(title=f"Scores — {Path(results).name}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("N evaluated", str(len(em_values)))
    table.add_row("N valid (no API error)", str(len(valid_answers)))
    table.add_row("Exact match (all)", f"{sum(em_values)/len(em_values):.3f}" if em_values else "—")
    table.add_row(
        "Exact match (valid only)",
        f"{sum(bool(a.exact_match) for a in valid_answers)/len(valid_answers):.3f}" if valid_answers else "—",
    )
    if f1_values:
        table.add_row("Mean set F1", f"{sum(f1_values)/len(f1_values):.3f}")
    table.add_row("Mean latency (s)", f"{sum(latencies)/len(latencies):.2f}" if latencies else "—")
    table.add_row("Errors", str(len(errors)))
    console.print(table)

    # Style breakdown if multiple styles exist
    styles_seen = sorted({a.style for a in answers})
    if len(styles_seen) > 1:
        st_table = Table(title="Breakdown by Style")
        st_table.add_column("Style")
        st_table.add_column("Valid / Total", justify="right")
        st_table.add_column("Accuracy (valid)", justify="right")
        for st in styles_seen:
            sub = [a for a in answers if a.style == st]
            sub_valid = [a for a in sub if a.error is None and a.exact_match is not None]
            acc = f"{sum(bool(a.exact_match) for a in sub_valid)/len(sub_valid):.3f}" if sub_valid else "—"
            st_table.add_row(st, f"{len(sub_valid)} / {len(sub)}", acc)
        console.print(st_table)

    if dataset and Path(dataset).exists():
        task_map = {t.task_id: t.task_type.value for t in TaskStore(dataset)}
        tt_buckets: dict[str, list] = {}
        for a in valid_answers:
            tt = task_map.get(a.task_id, "unknown")
            tt_buckets.setdefault(tt, []).append(a)
        if tt_buckets:
            tt_table = Table(title="Breakdown by Task Type (valid only)")
            tt_table.add_column("Task Type")
            tt_table.add_column("N", justify="right")
            tt_table.add_column("Accuracy", justify="right")
            for tt, items in sorted(tt_buckets.items()):
                acc = sum(bool(a.exact_match) for a in items) / len(items)
                tt_table.add_row(tt, str(len(items)), f"{acc:.3f}")
            console.print(tt_table)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

@main.command("export")
@click.option("--dataset", default="data/circuits.jsonl", show_default=True)
@click.option("--results-dir", default="results", show_default=True)
@click.option("--out", default="results/BENCHMARK_REPORT.md", show_default=True)
def export_report(dataset: str, results_dir: str, out: str) -> None:
    """Export a Markdown leaderboard and benchmark report."""
    from gridlens.tasks.store import ResultStore, TaskStore

    task_map = {t.task_id: t for t in TaskStore(dataset)} if Path(dataset).exists() else {}
    res_files = sorted(Path(results_dir).glob("*.jsonl"))

    lines = [
        "# GridLens Benchmark Report",
        "",
        f"- **Dataset:** `{dataset}` ({len(task_map)} tasks)",
        f"- **Result files:** {len(res_files)}",
        "",
        "## Leaderboard",
        "",
        "| Model | Valid / Total | Accuracy (Valid) | Accuracy (All) | Mean Latency (s) | Errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for rf in res_files:
        answers = ResultStore(rf).all()
        if not answers:
            continue
        model_id = answers[0].model_id
        valid = [a for a in answers if a.error is None and a.exact_match is not None]
        all_em = [a for a in answers if a.exact_match is not None]
        lats = [a.latency_s for a in answers if a.latency_s is not None]
        errs = sum(1 for a in answers if a.error is not None)
        acc_v = f"{sum(bool(a.exact_match) for a in valid)/len(valid):.1%}" if valid else "—"
        acc_a = f"{sum(bool(a.exact_match) for a in all_em)/len(all_em):.1%}" if all_em else "—"
        lat = f"{sum(lats)/len(lats):.2f}" if lats else "—"
        lines.append(f"| `{model_id}` | {len(valid)} / {len(answers)} | {acc_v} | {acc_a} | {lat} | {errs} |")

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(f"[green]✓ Benchmark report written to[/green] [cyan]{out_path}[/cyan]")


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------

@main.command()
@click.option("--dataset", required=True)
def info(dataset: str) -> None:
    """Print dataset statistics."""
    from gridlens.tasks.store import TaskStore
    from gridlens.tasks.schema import TaskType

    store = TaskStore(dataset)
    tasks = store.all()

    counts: dict[str, int] = {}
    for t in tasks:
        counts[t.task_type.value] = counts.get(t.task_type.value, 0) + 1

    table = Table(title=f"Dataset — {dataset}")
    table.add_column("Task type")
    table.add_column("Count", justify="right")
    for tt, c in counts.items():
        table.add_row(tt, str(c))
    table.add_row("[bold]Total[/bold]", f"[bold]{len(tasks)}[/bold]")
    console.print(table)


if __name__ == "__main__":
    main()
