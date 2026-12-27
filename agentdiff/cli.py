import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

import typer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .bench import (
    BenchMetrics,
    load_corpus,
    metrics_to_json,
    metrics_to_row,
    run_benchmark,
    scoreboard,
)
from .config import Settings
from .db import create_engine_and_sessionmaker
from .gate import Gate, GateExecutionError, to_finding
from .models import Decision, Finding, Severity
from .reviewer import PROMPT_VERSION, LLMError, Reviewer, ReviewFinding

app = typer.Typer(help="agentdiff tooling")

SEVERITY_ORDER = {
    Severity.NIT: 0,
    Severity.MINOR: 1,
    Severity.MAJOR: 2,
    Severity.BLOCKER: 3,
}

SEVERITY_COLORS = {
    Severity.BLOCKER: "31",
    Severity.MAJOR: "33",
    Severity.MINOR: "36",
    Severity.NIT: "2",
}

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _paint(text: str, code: str) -> str:
    if not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def _strip(text: str) -> str:
    return _ANSI.sub("", text)


def format_plain_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(_strip(cell)))
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths))]
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append("  ".join(c.ljust(widths[i] + len(c) - len(_strip(c))) for i, c in enumerate(row)))
    return "\n".join(lines)


SCOREBOARD = re.compile(r"(<!-- SCOREBOARD_START -->\n).*(<!-- SCOREBOARD_END -->)", re.DOTALL)


def write_scoreboard(results_dir: Path, results_file: Path, readme: Path | None) -> str:
    """Rebuild the tables from every saved result file."""
    table = scoreboard([json.loads(p.read_text()) for p in sorted(results_dir.glob("*.json"))])
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        "# agentdiff benchmark scoreboard\n\n"
        f"Written by `python -m agentdiff bench` from the files in `bench/results/`.\n\n{table}"
    )
    if readme is not None:
        readme.write_text(SCOREBOARD.sub(lambda m: m[1] + table + m[2], readme.read_text()))
    return table


async def _bench(
    *,
    model: str,
    effort: str,
    corpus_dir: Path,
    results_dir: Path,
    results_file: Path,
    readme: Path | None = None,
    repeats: int = 1,
    concurrency: int = 1,
    run_gate: bool = False,
    save_db: bool = False,
    settings: Settings | None = None,
    reviewer: Reviewer | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> BenchMetrics:
    settings = (settings or Settings()).model_copy(update={"model_id": model, "effort": effort})
    reviewer = reviewer or Reviewer(settings)
    cases = load_corpus(corpus_dir) * repeats
    metrics = await run_benchmark(
        cases, reviewer, model, PROMPT_VERSION, effort, concurrency=concurrency, gate=run_gate
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    target = results_dir / f"{corpus_dir.name}__{model}__{effort}.json"
    target.write_text(
        json.dumps(metrics_to_json(metrics, corpus_dir.name, repeats), indent=1) + "\n"
    )

    if save_db or session_factory is not None:
        engine = None
        if session_factory is None:
            engine, session_factory = create_engine_and_sessionmaker(settings.database_url)
        async with session_factory() as session:
            session.add(metrics_to_row(metrics))
            await session.commit()
        if engine is not None:
            await engine.dispose()

    typer.echo(write_scoreboard(results_dir, results_file, readme))
    return metrics


@app.command()
def bench(
    model: str = typer.Option("claude-opus-5", "--model"),
    effort: str = typer.Option("high", "--effort"),
    corpus: Path = typer.Option(Path("bench/corpus"), "--corpus"),
    repeats: int = typer.Option(1, "--repeats", help="Review every case this many times"),
    concurrency: int = typer.Option(8, "--concurrency", help="Reviews running at once"),
    run_gate: bool = typer.Option(False, "--gate", help="Also gate every suggested patch"),
    save_db: bool = typer.Option(False, "--save-db", help="Also store the score for the dashboard"),
) -> None:
    """Score one model on a corpus, save the run and rebuild the scoreboard."""
    asyncio.run(
        _bench(
            model=model,
            effort=effort,
            corpus_dir=corpus,
            results_dir=Path("bench/results"),
            results_file=Path("bench/RESULTS.md"),
            readme=Path("README.md"),
            repeats=repeats,
            concurrency=concurrency,
            run_gate=run_gate,
            save_db=save_db,
        )
    )


def _git_diff(repo: Path, base: str, head: str) -> str:
    result = subprocess.run(
        ["git", "diff", base, head],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        typer.echo(f"git diff failed: {result.stderr.strip()}", err=True)
        raise typer.Exit(code=1)
    return result.stdout


def _finding_row(finding: ReviewFinding) -> list[str]:
    location = finding.file_path
    if finding.start_line is not None:
        location += f":{finding.start_line}"
        if finding.end_line is not None and finding.end_line != finding.start_line:
            location += f"-{finding.end_line}"
    return [
        _paint(finding.severity.value, SEVERITY_COLORS[finding.severity]),
        finding.category.value,
        location,
        finding.title,
        f"{finding.confidence:.2f}",
    ]


async def _review(
    base: str,
    head: str,
    repo: Path,
    json_output: bool,
    settings: Settings | None = None,
    reviewer: Reviewer | None = None,
) -> None:
    settings = settings or Settings()
    reviewer = reviewer or Reviewer(settings)
    diff = _git_diff(repo, base, head)
    try:
        outcome = await reviewer.review(diff=diff)
    except LLMError as exc:
        typer.echo(f"review failed: {exc}", err=True)
        raise typer.Exit(code=1)
    if json_output:
        typer.echo(outcome.result.model_dump_json(indent=2))
        return
    if not outcome.result.findings:
        typer.echo("No findings.")
        return
    rows = [
        _finding_row(f)
        for f in sorted(
            outcome.result.findings,
            key=lambda f: -SEVERITY_ORDER[f.severity],
        )
    ]
    typer.echo(
        format_plain_table(
            ["SEVERITY", "CATEGORY", "LOCATION", "TITLE", "CONF"], rows
        )
    )
    typer.echo(
        f"tokens in/out/cache_read: {outcome.input_tokens}/{outcome.output_tokens}/"
        f"{outcome.cache_read_tokens}  cost_usd={outcome.cost_usd}  "
        f"latency_ms={outcome.latency_ms}"
    )


@app.command()
def review(
    base: str = typer.Option(..., "--base", help="Base SHA or ref"),
    head: str = typer.Option(..., "--head", help="Head SHA or ref"),
    repo: Path = typer.Option(Path("."), "--repo"),
    json_output: bool = typer.Option(False, "--json", help="Print raw JSON"),
) -> None:
    """Review the diff between two SHAs and print the findings."""
    asyncio.run(_review(base=base, head=head, repo=repo, json_output=json_output))


async def _gate(
    base: str,
    head: str,
    repo: Path,
    fail_on: str,
    settings: Settings | None = None,
    reviewer: Reviewer | None = None,
) -> int:
    settings = settings or Settings(workspace_dir=repo)
    reviewer = reviewer or Reviewer(settings)
    threshold = Severity(fail_on)
    diff = _git_diff(repo, base, head)
    try:
        outcome = await reviewer.review(diff=diff)
    except LLMError as exc:
        typer.echo(f"review failed: {exc}", err=True)
        return 1
    findings = [to_finding(f) for f in outcome.result.findings]
    try:
        pairs = await Gate(settings, reviewer).gate_all(findings, head)
    except GateExecutionError as exc:
        typer.echo(f"gate failed: {exc}", err=True)
        return 1

    rows: list[list[str]] = []
    failing: list[Finding] = []
    for finding, decision in pairs:
        rows.append(
            [
                _paint(finding.severity.value, SEVERITY_COLORS[finding.severity]),
                _paint(decision.decision.value, "32" if decision.decision == Decision.ACCEPTED else "31"),
                decision.reason.value,
                decision.verification or "-",
                finding.file_path,
                finding.title,
            ]
        )
        if (
            decision.decision == Decision.ACCEPTED
            and SEVERITY_ORDER[finding.severity] >= SEVERITY_ORDER[threshold]
        ):
            failing.append(finding)

    typer.echo(
        format_plain_table(
            ["SEVERITY", "DECISION", "REASON", "VERIFIED", "LOCATION", "TITLE"],
            rows,
        )
    )
    accepted = sum(1 for _, d in pairs if d.decision == Decision.ACCEPTED)
    rejected = len(pairs) - accepted
    typer.echo(f"accepted={accepted} rejected={rejected} fail_on={fail_on}")
    if failing:
        typer.echo(
            f"FAIL: {len(failing)} accepted finding(s) at or above {fail_on} severity",
            err=True,
        )
        return 1
    return 0


@app.command()
def gate(
    base: str = typer.Option(..., "--base", help="Base SHA or ref"),
    head: str = typer.Option(..., "--head", help="Head SHA or ref"),
    repo: Path = typer.Option(Path("."), "--repo"),
    fail_on: str = typer.Option("major", "--fail-on", help="blocker|major|minor"),
) -> None:
    """Review the diff, gate every suggestion behind the test suite, fail on accepted findings."""
    code = asyncio.run(_gate(base=base, head=head, repo=repo, fail_on=fail_on))
    raise typer.Exit(code=code)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Run the API server."""
    import uvicorn

    uvicorn.run("agentdiff.main:app", host=host, port=port)
