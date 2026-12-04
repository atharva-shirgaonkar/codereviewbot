# CodeReviewBot

CodeReviewBot is a Python agent that reviews GitHub pull requests, gathers relevant code through tools, and produces structured review comments; its quality will be evaluated on public benchmarks.

Work in progress. Built with AI assistance.

## Architecture

```mermaid
flowchart LR
    PR[GitHub pull request] --> Agent[Agent loop]
    Agent --> Tools[GitHub tools]
    Agent --> LLM[LLM client]
    Tools --> Agent
    LLM --> Agent
    Agent --> Review[Review JSON]
    Review --> Eval[Evaluation harness]
    Eval --> Metrics[Metrics]
```

## Run locally

In Windows PowerShell, create and activate a virtual environment, then install the project and development tools:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest -v
```

Run a pull request review with `python -m codereviewbot.cli owner/repo 123`. Comments are dry-run by default; use `--post-comments` to enable posting. Run an evaluation with `python -m codereviewbot.eval.cli --cases data/cases.jsonl --out results/run1`.

## Making your own cases

Create a JSONL file with one case object per line. Each row uses `case_id`, `repo` (`owner/name`), `pr_number`, `language`, and an `issues` list. Each issue has a repository-relative `path`, its `line` in the new file version, and a concise `description` of the real problem. Label issues only when the pull request contains a demonstrable bug or regression; use the changed-file line where a review comment should point.

Example row:

```json
{"case_id":"my-example-1","repo":"owner/project","pr_number":42,"language":"python","issues":[{"path":"src/example.py","line":18,"description":"The new branch returns before closing the file."}]}
```

Run the complete review, judge scoring, noise analysis, and report flow with `python -m codereviewbot.eval.cli --cases data/cases.jsonl --out results/run1 --run-all`. Add `--limit N` for a smaller run or `--resume` to skip case results already saved in that output directory. Set `LLM_JUDGE_MODEL` to use a separate judge model; by default it follows `LLM_MODEL`.

## Results

<!-- RESULTS:START -->
No benchmark results yet.

| Precision | Recall | F1 | Noise rate | Cost per PR | Latency | Model | Date | Command |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |
<!-- RESULTS:END -->

Populate the table from saved evaluation runs with `python -m codereviewbot.eval.cli --update-readme results/run1`.

## Loop vs LangGraph

Install the optional graph engine with `pip install -e ".[graph]"` and compare both engines on the same evaluation cases using `--engine loop` or `--engine graph`.

| Engine | Model | Precision | Recall | F1 | Cost | Latency | Date | Command |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## Webhook

Install the optional server dependencies with `pip install -e ".[server]"`. Set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` for reviews. Start the server in PowerShell with `uvicorn codereviewbot.server.app:app --host 127.0.0.1 --port 8000`, then open `http://127.0.0.1:8000/` for the browser review form. Form submissions are dry-run by default; allow posting only by checking the form option. For GitHub webhook use, also set `GITHUB_WEBHOOK_SECRET`; expose port 8000 with a tunnel such as `ngrok http 8000` and set the GitHub webhook URL to the tunnel address ending in `/webhook`. `GITHUB_TOKEN` is optional for GitHub API rate limits.

## Deploy

Build and start the webhook container with `docker compose up --build`. Docker Compose reads credentials from the local `.env` file; no secrets are included in the image.

## Limitations

- The current evaluation set is small and hand-made.
- Local model runs use a small model.
- The LLM judge has been hand-checked on N decisions (N to be filled in after hand-checking).
- Reviews run in-process; there is no queue.

## What it misses

Not evaluated yet. This section will describe known limitations after benchmark results are available.
