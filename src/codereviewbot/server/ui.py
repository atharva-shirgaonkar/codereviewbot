"""Small browser interface for running a pull request review."""

import logging
import re

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ..agent.llm_client import HttpLLMClient
from ..agent.loop import run_review
from ..models import ReviewParseError
from ..usage import UsageTracker


logger = logging.getLogger(__name__)
router = APIRouter()
_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class ReviewRequest(BaseModel):
    """Inputs accepted from the review form."""

    repo: str = Field(min_length=3, max_length=200)
    pr_number: int = Field(gt=0)
    post_comments: bool = False


@router.get("/", response_class=HTMLResponse)
async def review_page() -> str:
    """Serve the single-page review form."""
    return _PAGE


@router.post("/api/review")
async def start_review(request: ReviewRequest) -> dict[str, object]:
    """Run one review and return its findings and usage."""
    repo = request.repo.strip()
    if not _REPO_PATTERN.fullmatch(repo):
        raise HTTPException(status_code=422, detail="Enter a repository as owner/name.")

    tracker = UsageTracker()
    try:
        result = await run_in_threadpool(
            run_review,
            repo,
            request.pr_number,
            HttpLLMClient(),
            tracker=tracker,
            dry_run=not request.post_comments,
        )
    except ReviewParseError as error:
        raise HTTPException(
            status_code=502,
            detail=f"The model returned an invalid review ({error.reason}).",
        ) from None
    except Exception as error:
        logger.warning("Browser review failed (%s).", type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail=f"Review failed ({type(error).__name__}). Check the server log and settings.",
        ) from None

    return {"review": result.model_dump(mode="json"), "usage": tracker.summary()}


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CodeReviewBot</title>
  <style>
    :root { color-scheme: dark; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; color: #e8edf5; background: #10151d; }
    main { width: min(960px, calc(100% - 36px)); margin: 64px auto; }
    .eyebrow { color: #77d9b2; font-size: 12px; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
    h1 { margin: 12px 0 8px; font-size: clamp(34px, 6vw, 54px); letter-spacing: -.045em; }
    .intro { max-width: 620px; margin: 0; color: #aab5c4; line-height: 1.65; }
    .panel { margin-top: 32px; padding: 28px; border: 1px solid #2b3543; border-radius: 18px; background: #171e28; box-shadow: 0 24px 80px #0004; }
    form { display: grid; grid-template-columns: 1fr 150px; gap: 18px; align-items: end; }
    label { display: grid; gap: 8px; color: #cbd5e1; font-size: 13px; font-weight: 600; }
    input { width: 100%; padding: 12px 13px; border: 1px solid #394656; border-radius: 9px; color: #f8fafc; background: #10151d; font: inherit; }
    input:focus { outline: 2px solid #55cda2; border-color: transparent; }
    .options { grid-column: 1 / -1; display: flex; align-items: center; gap: 10px; color: #aab5c4; font-size: 13px; }
    .options input { width: 16px; height: 16px; accent-color: #55cda2; }
    button { grid-column: 1 / -1; justify-self: start; border: 0; border-radius: 9px; padding: 12px 18px; color: #07130f; background: #77d9b2; font: inherit; font-weight: 750; cursor: pointer; }
    button:disabled { opacity: .55; cursor: wait; }
    .hint { margin: 14px 0 0; color: #8190a2; font-size: 12px; }
    #status { min-height: 22px; margin: 20px 0 0; color: #f3c879; font-size: 14px; }
    #result { display: none; margin-top: 20px; }
    .summary { padding: 18px; border-left: 3px solid #77d9b2; border-radius: 5px; background: #10151d; line-height: 1.6; }
    .meta { display: flex; flex-wrap: wrap; gap: 9px; margin: 14px 0; }
    .pill { padding: 7px 10px; border: 1px solid #303b49; border-radius: 99px; color: #b9c5d4; font-size: 12px; }
    .finding { margin-top: 10px; padding: 15px 17px; border: 1px solid #303b49; border-radius: 10px; background: #131a23; }
    .finding-head { display: flex; justify-content: space-between; gap: 12px; color: #dce5ef; font-size: 13px; }
    .severity { color: #f3c879; text-transform: uppercase; font-size: 11px; font-weight: 750; }
    .finding p { margin: 9px 0 0; color: #aab5c4; line-height: 1.55; }
    details { margin-top: 18px; color: #9aa8b8; font-size: 13px; }
    pre { overflow: auto; padding: 16px; border-radius: 9px; background: #0c1117; color: #c3d0df; }
    @media (max-width: 600px) { main { margin-top: 38px; } .panel { padding: 20px; } form { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<main>
  <div class="eyebrow">Pull request review</div>
  <h1>CodeReviewBot</h1>
  <p class="intro">Get a focused review of a GitHub pull request. Findings include file paths, line numbers, and severity.</p>
  <section class="panel">
    <form id="review-form">
      <label>GitHub repository
        <input name="repo" placeholder="owner/repository" required autocomplete="off">
      </label>
      <label>Pull request number
        <input name="pr_number" type="number" min="1" placeholder="123" required>
      </label>
      <label class="options"><input name="post_comments" type="checkbox"> Allow the bot to post comments on GitHub</label>
      <button id="submit" type="submit">Review pull request</button>
    </form>
    <p class="hint">Comments stay in dry-run mode unless you enable the checkbox. A configured model and GitHub access are required.</p>
    <div id="status" role="status"></div>
    <div id="result"></div>
  </section>
</main>
<script>
const form = document.querySelector('#review-form');
const button = document.querySelector('#submit');
const statusBox = document.querySelector('#status');
const resultBox = document.querySelector('#result');
function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}
function showReview(data) {
  resultBox.replaceChildren();
  const review = data.review;
  resultBox.append(element('div', 'summary', review.summary || 'No summary was provided.'));
  const usage = data.usage;
  const meta = element('div', 'meta');
  meta.append(element('span', 'pill', `${review.comments.length} finding(s)`));
  meta.append(element('span', 'pill', `${usage.total_tokens} tokens`));
  meta.append(element('span', 'pill', usage.cost_usd === null ? 'Cost unknown' : `$${usage.cost_usd.toFixed(6)}`));
  resultBox.append(meta);
  if (!review.comments.length) resultBox.append(element('div', 'finding', 'No issues found.'));
  for (const comment of review.comments) {
    const card = element('article', 'finding');
    const head = element('div', 'finding-head');
    head.append(element('strong', '', `${comment.path}:${comment.line}`));
    head.append(element('span', 'severity', comment.severity));
    card.append(head, element('p', '', comment.message));
    resultBox.append(card);
  }
  const details = document.createElement('details');
  details.append(element('summary', '', 'View raw review JSON'));
  details.append(element('pre', '', JSON.stringify(review, null, 2)));
  resultBox.append(details);
  resultBox.style.display = 'block';
}
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  resultBox.style.display = 'none';
  statusBox.textContent = 'Reviewing… this can take a little while for local models.';
  button.disabled = true;
  const values = new FormData(form);
  try {
    const response = await fetch('/api/review', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        repo: values.get('repo'), pr_number: Number(values.get('pr_number')),
        post_comments: values.has('post_comments')
      })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Review request failed.');
    statusBox.textContent = 'Review complete.';
    showReview(data);
  } catch (error) {
    statusBox.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
</script>
</body>
</html>"""
