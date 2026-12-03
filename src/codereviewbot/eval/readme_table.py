"""Update the README results block from saved evaluation run files."""

import json
from pathlib import Path
from typing import Any


RESULTS_START = "<!-- RESULTS:START -->"
RESULTS_END = "<!-- RESULTS:END -->"
_HEADERS = (
    "Engine",
    "Model",
    "Cases run",
    "Errors",
    "Precision",
    "Recall",
    "F1",
    "Noise rate",
    "Cost per PR",
    "Latency",
    "Date",
    "Command",
)


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object, returning no values for a missing optional run file."""
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read evaluation file: {path.name}.") from error
    if not isinstance(value, dict):
        raise ValueError(f"Evaluation file must contain a JSON object: {path.name}.")
    return value


def _known(value: Any) -> str:
    """Format a saved value, using unknown rather than inventing a default."""
    if value is None or value == "":
        return "unknown"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _run_row(run_dir: Path) -> tuple[str, ...]:
    """Read fields for one run from its summary and score documents."""
    summary = _read_json(run_dir / "summary.json")
    scores = _read_json(run_dir / "scores.json")
    summary_aggregate = summary.get("aggregate")
    scores_aggregate = scores.get("aggregate")
    aggregate = summary_aggregate if isinstance(summary_aggregate, dict) else scores_aggregate
    aggregate = aggregate if isinstance(aggregate, dict) else {}
    summary_noise = summary.get("noise")
    scores_noise = scores.get("noise")
    noise = summary_noise if isinstance(summary_noise, dict) else scores_noise
    noise = noise if isinstance(noise, dict) else {}
    model = summary.get("reviewer_model") or summary.get("model") or scores.get("reviewer_model")
    cases = summary.get("cases_run", summary.get("case_count", scores.get("case_count")))
    errors = summary.get("cases_errored", summary.get("error_count", scores.get("error_count")))
    date_value = summary.get("run_timestamp")
    date = date_value.split("T", 1)[0] if isinstance(date_value, str) else None
    return (
        _known(summary.get("engine")),
        _known(model),
        _known(cases),
        _known(errors),
        _known(aggregate.get("micro_precision")),
        _known(aggregate.get("micro_recall")),
        _known(aggregate.get("micro_f1")),
        _known(noise.get("noise_rate")),
        _known(aggregate.get("mean_cost_usd")),
        _known(aggregate.get("mean_latency_seconds")),
        _known(date),
        _known(summary.get("command")),
    )


def _cell(value: str) -> str:
    """Escape cell separators and line breaks in Markdown values."""
    return value.replace("|", "\\|").replace("\n", " ")


def update_readme_results(readme_path: Path, run_dirs: list[Path]) -> None:
    """Replace only the marked results block using saved evaluation values."""
    try:
        with readme_path.open("r", encoding="utf-8", newline="") as readme_file:
            document = readme_file.read()
    except OSError as error:
        raise ValueError(f"Could not read README file: {readme_path}.") from error
    if document.count(RESULTS_START) != 1 or document.count(RESULTS_END) != 1:
        raise ValueError("README must contain one RESULTS:START and one RESULTS:END marker.")
    start = document.index(RESULTS_START) + len(RESULTS_START)
    end = document.index(RESULTS_END)
    if end < start:
        raise ValueError("README results markers are out of order.")

    lines = ["", "| " + " | ".join(_HEADERS) + " |", "| " + " | ".join("---" for _ in _HEADERS) + " |"]
    for run_dir in run_dirs:
        lines.append("| " + " | ".join(_cell(value) for value in _run_row(Path(run_dir))) + " |")
    updated = document[:start] + "\n".join(lines) + "\n" + document[end:]
    try:
        with readme_path.open("w", encoding="utf-8", newline="") as readme_file:
            readme_file.write(updated)
    except OSError as error:
        raise ValueError(f"Could not update README file: {readme_path}.") from error
