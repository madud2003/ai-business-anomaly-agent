import json
from pathlib import Path
from typing import Any


def write_report(
    report: dict[str, Any],
    report_dir: str | Path,
    *,
    legacy_report_path: str | Path | None = None,
) -> dict[str, str]:
    directory = Path(report_dir)
    directory.mkdir(parents=True, exist_ok=True)
    run_id = report.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Report must have a run_id.")

    json_path = directory / f"evaluation-{run_id}.json"
    markdown_path = directory / f"evaluation-{run_id}.md"
    paths = {
        "json": str(json_path),
        "summary": str(markdown_path),
    }
    if legacy_report_path is not None:
        paths["legacy_json"] = str(Path(legacy_report_path))
    report["report_paths"] = paths
    _write_json(report, json_path)
    markdown_path.write_text(
        render_summary(report),
        encoding="utf-8",
    )
    if legacy_report_path is not None:
        legacy_path = Path(legacy_report_path)
        _write_json(report, legacy_path)
    return paths


def load_report(path: str | Path) -> dict[str, Any]:
    report_path = Path(path)
    try:
        with report_path.open(encoding="utf-8") as file:
            report = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to load evaluation report: {path}") from error
    if not isinstance(report, dict) or not isinstance(
        report.get("run_id"), str
    ):
        raise ValueError("Evaluation report has an invalid structure.")
    return report


def load_history(
    report_dir: str | Path,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer.")
    directory = Path(report_dir)
    if not directory.exists():
        return []

    reports = []
    for path in sorted(
        directory.glob("evaluation-*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )[:limit]:
        reports.append(load_report(path))
    return reports


def render_summary(report: dict[str, Any]) -> str:
    scorecard = report.get("scorecard", {})
    lines = [
        "# Offline Evaluation Summary",
        "",
        f"- Run ID: `{report.get('run_id', 'unknown')}`",
        f"- Timestamp: {report.get('timestamp', 'unknown')}",
        f"- Dataset version: {report.get('dataset_version', 'unknown')}",
        (
            f"- Cases: {report.get('passed_cases', 0)} passed / "
            f"{report.get('total_cases', report.get('total_test_cases', 0))} total"
        ),
        (
            f"- Overall score: "
            f"{_format_percent(scorecard.get('overall_score'))}"
        ),
        f"- Quality status: {scorecard.get('quality_status', 'Unavailable')}",
        "",
        "## Detection benchmark",
        "",
        "| Detector | Precision | Recall | F1 | Accuracy | Specificity | False positive rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in report.get("detection_benchmarks", {}).items():
        metrics = result.get("metrics", {})
        lines.append(
            "| "
            + " | ".join([
                name,
                *(
                    _format_fraction(metrics.get(metric))
                    for metric in (
                        "precision",
                        "recall",
                        "f1",
                        "accuracy",
                        "specificity",
                        "false_positive_rate",
                    )
                ),
            ])
            + " |"
        )

    lines.extend(["", "## Evaluation dimensions", ""])
    for name, score in scorecard.get("dimension_scores", {}).items():
        lines.append(f"- {name.replace('_', ' ').title()}: {_format_percent(score)}")
    for section_name in (
        "reasoning_evaluation",
        "tool_evaluation",
        "reliability_evaluation",
    ):
        section = report.get(section_name, {})
        lines.append(
            f"- {section_name.replace('_', ' ').title()} pass rate: "
            f"{section.get('passed_cases', 0)}/"
            f"{section.get('total_cases', 0)}"
        )
    lines.extend(["", "## Regression", ""])
    regression = report.get("regression_results", {})
    lines.append(f"- Status: {regression.get('status', 'not_compared')}")
    for warning in report.get("warnings", []):
        lines.append(f"- Warning: {warning}")
    for failure in report.get("errors", []):
        lines.append(
            f"- Error in {failure.get('test_id', 'run')}: "
            f"{failure.get('message', failure.get('type', 'unknown error'))}"
        )
    lines.extend([
        "",
        "> This is a deterministic synthetic offline benchmark, not an "
        "industry-standard score or real-world performance guarantee.",
        "",
    ])
    return "\n".join(lines)


def _write_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")


def _format_fraction(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return "N/A"


def _format_percent(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.1f}%"
    return "N/A"
