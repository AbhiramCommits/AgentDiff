import asyncio
import json
import logging
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from .config import Settings
from .gate import Gate, to_finding
from .models import BenchmarkResult, Category, Severity
from .reviewer import LLMError, Reviewer, ReviewFinding

logger = logging.getLogger(__name__)

CONFIG_SEPARATOR = "@"


@dataclass(frozen=True)
class GroundTruthDefect:
    id: str
    file: str
    line_range: tuple[int, int]
    category: Category
    severity: Severity


@dataclass(frozen=True)
class CorpusCase:
    name: str
    patch: str
    defects: list[GroundTruthDefect]
    before: Path | None = None

    @property
    def is_clean(self) -> bool:
        return not self.defects


def config_name(model_id: str, prompt_version: str, effort: str) -> str:
    return CONFIG_SEPARATOR.join([model_id, prompt_version, effort])


def parse_config_name(name: str) -> tuple[str, str, str]:
    parts = name.split(CONFIG_SEPARATOR)
    if len(parts) != 3 or not all(parts):
        raise ValueError(
            f"invalid config name '{name}': expected model@{CONFIG_SEPARATOR}"
            f"prompt_version@{CONFIG_SEPARATOR}effort"
        )
    return parts[0], parts[1], parts[2]


def load_corpus(corpus_dir: Path) -> list[CorpusCase]:
    cases: list[CorpusCase] = []
    for case_dir in sorted(corpus_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        patch_file = case_dir / "patch.diff"
        expected_file = case_dir / "expected.json"
        if not patch_file.exists() or not expected_file.exists():
            raise ValueError(
                f"corpus case '{case_dir.name}' is missing patch.diff or expected.json"
            )
        raw = json.loads(expected_file.read_text())
        defects: list[GroundTruthDefect] = []
        ids: set[str] = set()
        for entry in raw.get("defects", []):
            start, end = int(entry["line_range"][0]), int(entry["line_range"][1])
            if start > end:
                raise ValueError(f"corpus case '{case_dir.name}': line_range start > end")
            defect_id = str(entry["id"])
            if defect_id in ids:
                raise ValueError(f"corpus case '{case_dir.name}': duplicate defect id")
            ids.add(defect_id)
            defects.append(
                GroundTruthDefect(
                    id=defect_id,
                    file=str(entry["file"]),
                    line_range=(start, end),
                    category=Category(entry["category"]),
                    severity=Severity(entry["severity"]),
                )
            )
        cases.append(
            CorpusCase(
                name=case_dir.name,
                patch=patch_file.read_text(),
                defects=defects,
                before=case_dir / "before",
            )
        )
    return cases


def _normalize_path(path: str) -> str:
    cleaned = path.strip()
    for prefix in ("a/", "b/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    return cleaned.strip("./")


def _paths_match(finding_path: str, defect_path: str) -> bool:
    finding = _normalize_path(finding_path)
    defect = _normalize_path(defect_path)
    if finding == defect:
        return True
    return finding.endswith("/" + defect) or defect.endswith("/" + finding)


def _lines_overlap(
    finding_start: int | None,
    finding_end: int | None,
    defect_start: int,
    defect_end: int,
) -> bool:
    if finding_start is None or finding_end is None:
        return False
    return finding_start <= defect_end and defect_start <= finding_end


@dataclass(frozen=True)
class MatchOutcome:
    true_positives: int
    false_positives: int
    false_negatives: int


def match_findings(
    findings: list[ReviewFinding],
    defects: list[GroundTruthDefect],
    *,
    any_category: bool = False,
) -> MatchOutcome:
    unmatched = list(defects)
    true_positives = 0
    false_positives = 0
    for finding in findings:
        matched_index: int | None = None
        for index, defect in enumerate(unmatched):
            if (
                _paths_match(finding.file_path, defect.file)
                and (any_category or finding.category == defect.category)
                and _lines_overlap(
                    finding.start_line,
                    finding.end_line,
                    defect.line_range[0],
                    defect.line_range[1],
                )
            ):
                matched_index = index
                break
        if matched_index is None:
            false_positives += 1
        else:
            true_positives += 1
            unmatched.pop(matched_index)
    return MatchOutcome(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=len(unmatched),
    )


@dataclass(frozen=True)
class CaseScore:
    case: str
    clean: bool
    failed: bool
    true_positives: int
    false_positives: int
    false_negatives: int
    latency_ms: int
    cost_usd: Decimal
    found_any_category: int = 0
    findings: list[dict[str, Any]] = field(default_factory=list)
    gate: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class BenchMetrics:
    model_id: str
    prompt_version: str
    effort: str
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    mean_latency_ms: float
    mean_cost_usd: Decimal
    clean_false_positive_rate: float
    total_cases: int
    clean_cases: int
    per_case: list[CaseScore]

    @property
    def config(self) -> str:
        return config_name(self.model_id, self.prompt_version, self.effort)


def _aggregate(scores: list[CaseScore]) -> tuple[int, int, int]:
    return (
        sum(s.true_positives for s in scores),
        sum(s.false_positives for s in scores),
        sum(s.false_negatives for s in scores),
    )


def _build_head(case: CorpusCase, repo: Path) -> str:
    """A git repository whose HEAD is the case after its patch."""
    if case.before is None:
        raise ValueError(f"corpus case '{case.name}' has no before/ directory")
    for source in case.before.iterdir():
        if source.is_file():
            (repo / source.name).write_bytes(source.read_bytes())
    (repo / "case.diff").write_text(case.patch)

    def git(*args: str) -> str:
        identity = ["-c", "user.name=bench", "-c", "user.email=bench@example.com"]
        return subprocess.run(
            ["git", *identity, *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git("apply", "case.diff")
    (repo / "case.diff").unlink()
    git("add", ".")
    git("commit", "-q", "-m", "head")
    return git("rev-parse", "HEAD")


async def gate_case(
    case: CorpusCase, findings: list[ReviewFinding], reviewer: Reviewer
) -> list[dict[str, Any]]:
    """Run every finding's patch through the gate, in the order of the findings."""
    with tempfile.TemporaryDirectory() as directory:
        head = _build_head(case, Path(directory))
        settings: Settings = reviewer.settings.model_copy(
            update={
                "workspace_dir": Path(directory),
                "coverage_package": "app",
                "gate_timeout_seconds": 30,
                "gate_concurrency": 2,
            }
        )
        pairs = await Gate(settings, reviewer).gate_all([to_finding(f) for f in findings], head)
    return [
        {
            "decision": d.decision.value,
            "reason": d.reason.value,
            "verification": d.verification,
            "tests_passed": d.tests_passed,
            "tests_failed": d.tests_failed,
        }
        for _, d in pairs
    ]


async def run_benchmark(
    cases: list[CorpusCase],
    reviewer: Reviewer,
    model_id: str,
    prompt_version: str,
    effort: str,
    *,
    concurrency: int = 1,
    gate: bool = False,
) -> BenchMetrics:
    slots = asyncio.Semaphore(concurrency)
    gates = asyncio.Semaphore(2)

    async def score(case: CorpusCase) -> CaseScore:
        started = time.monotonic()
        try:
            async with slots:
                outcome = await reviewer.review(diff=case.patch)
        except LLMError as exc:
            logger.warning("benchmark case '%s' failed: %s", case.name, exc)
            return CaseScore(
                case=case.name,
                clean=case.is_clean,
                failed=True,
                true_positives=0,
                false_positives=0,
                false_negatives=len(case.defects),
                latency_ms=int((time.monotonic() - started) * 1000),
                cost_usd=Decimal("0.0"),
            )
        findings = outcome.result.findings
        matched = match_findings(findings, case.defects)
        decisions: list[dict[str, Any]] = []
        if gate and findings:
            async with gates:
                decisions = await gate_case(case, findings, reviewer)
        return CaseScore(
            case=case.name,
            clean=case.is_clean,
            failed=False,
            true_positives=matched.true_positives,
            false_positives=matched.false_positives,
            false_negatives=matched.false_negatives,
            latency_ms=outcome.latency_ms,
            cost_usd=outcome.cost_usd,
            found_any_category=match_findings(
                findings, case.defects, any_category=True
            ).true_positives,
            findings=[f.model_dump(mode="json") for f in findings],
            gate=decisions,
        )

    scores = list(await asyncio.gather(*(score(case) for case in cases)))

    true_positives, false_positives, false_negatives = _aggregate(scores)
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    successful = [s for s in scores if not s.failed]
    mean_latency_ms = (
        sum(s.latency_ms for s in successful) / len(successful) if successful else 0.0
    )
    mean_cost_usd = (
        sum((s.cost_usd for s in successful), start=Decimal("0")) / len(successful)
        if successful
        else Decimal("0")
    ).quantize(Decimal("0.000001"))

    clean_scores = [s for s in scores if s.clean]
    clean_false_positive_rate = (
        sum(s.false_positives for s in clean_scores) / len(clean_scores)
        if clean_scores
        else 0.0
    )

    return BenchMetrics(
        model_id=model_id,
        prompt_version=prompt_version,
        effort=effort,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        mean_latency_ms=round(mean_latency_ms, 2),
        mean_cost_usd=mean_cost_usd,
        clean_false_positive_rate=round(clean_false_positive_rate, 6),
        total_cases=len(cases),
        clean_cases=len(clean_scores),
        per_case=scores,
    )


def metrics_to_row(metrics: BenchMetrics) -> BenchmarkResult:
    return BenchmarkResult(
        model_id=metrics.model_id,
        prompt_version=metrics.prompt_version,
        effort=metrics.effort,
        true_positives=metrics.true_positives,
        false_positives=metrics.false_positives,
        false_negatives=metrics.false_negatives,
        precision=metrics.precision,
        recall=metrics.recall,
        f1=metrics.f1,
        mean_latency_ms=metrics.mean_latency_ms,
        mean_cost_usd=metrics.mean_cost_usd,
        clean_false_positive_rate=metrics.clean_false_positive_rate,
        total_cases=metrics.total_cases,
        clean_cases=metrics.clean_cases,
    )


def metrics_to_json(metrics: BenchMetrics, corpus: str, repeats: int) -> dict[str, Any]:
    data = asdict(metrics)
    data["corpus"], data["repeats"] = corpus, repeats
    data["mean_cost_usd"] = float(metrics.mean_cost_usd)
    for case in data["per_case"]:
        case["cost_usd"] = float(case["cost_usd"])
    return data


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def scoreboard(results: list[dict[str, Any]]) -> str:
    """Tables for RESULTS.md and the README, built only from saved result files."""
    results = sorted(results, key=lambda r: (r["corpus"], -r["f1"], r["mean_cost_usd"]))
    score_rows: list[list[str]] = []
    gate_rows: list[list[str]] = []
    for r in results:
        name = config_name(r["model_id"], r["prompt_version"], r["effort"])
        cases = r["per_case"]
        defects = r["true_positives"] + r["false_negatives"]
        located = sum(c["found_any_category"] for c in cases)
        score_rows.append(
            [
                r["corpus"], name, str(r["total_cases"]),
                f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1']:.2f}",
                f"{located} of {defects}",
                f"{r['clean_false_positive_rate']:.2f}",
                f"{r['mean_latency_ms'] / 1000:.1f} s", f"${r['mean_cost_usd']:.5f}",
                str(sum(c["failed"] for c in cases)),
            ]
        )
        decisions = [d for c in cases for d in c["gate"]]
        if decisions:
            reasons = Counter(d["reason"] for d in decisions)
            accepted = [d for d in decisions if d["decision"] == "accepted"]
            verified = sum(d["verification"] == "verified" for d in accepted)
            gate_rows.append(
                [
                    r["corpus"], name, str(len(decisions)), str(reasons["no_patch"]),
                    str(reasons["patch_did_not_apply"]), str(reasons["tests_failed"]),
                    str(reasons["coverage_dropped"]), str(len(accepted)), str(verified),
                ]
            )
    lines = _table(
        ["corpus", "config", "reviews", "precision", "recall", "F1", "bug located (any category)",
         "false alarms per clean diff", "mean latency", "mean cost", "failed calls"],
        score_rows,
    )
    if gate_rows:
        lines += ["", "What the gate did with every finding:", ""] + _table(
            ["corpus", "config", "findings", "no patch", "did not apply", "tests failed",
             "coverage dropped", "accepted", "verified by a test"],
            gate_rows,
        )
    return "\n".join(lines) + "\n"
