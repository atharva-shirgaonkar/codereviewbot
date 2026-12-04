"""FastAPI endpoint for signed GitHub pull request webhooks."""

import json
import logging
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

from ..agent.llm_client import HttpLLMClient
from ..agent.loop import run_review
from ..config import get_settings
from .dedupe import DeliveryStore, InMemoryDeliveryStore
from .signature import verify_signature
from .ui import router as ui_router


logger = logging.getLogger(__name__)
app = FastAPI(title="CodeReviewBot webhook")
app.include_router(ui_router)
delivery_store: DeliveryStore = InMemoryDeliveryStore()
_REVIEW_ACTIONS = {"opened", "synchronize", "reopened"}


def _review_in_background(repo: str, pr_number: int, dry_run: bool) -> None:
    """Run a review without allowing background failures to escape or leak data."""
    try:
        run_review(repo, pr_number, HttpLLMClient(), dry_run=dry_run)
    except Exception as error:
        logger.warning("Background pull request review failed (%s).", type(error).__name__)


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the webhook process is available."""
    return {"status": "ok"}


@app.post("/webhook")
async def webhook(request: Request, background_tasks: BackgroundTasks) -> dict[str, str]:
    """Verify and queue supported pull request deliveries."""
    body = await request.body()
    settings = get_settings()
    secret = (
        settings.github_webhook_secret.get_secret_value()
        if settings.github_webhook_secret is not None
        else ""
    )
    if not secret:
        raise HTTPException(status_code=500, detail="GitHub webhook secret is not configured.")
    signature = request.headers.get("X-Hub-Signature-256")
    if not verify_signature(secret, body, signature):
        raise HTTPException(status_code=401, detail="Invalid webhook signature.")

    if request.headers.get("X-GitHub-Event") != "pull_request":
        return {"status": "ignored"}
    try:
        payload: Any = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Webhook payload must be valid JSON.") from None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Webhook payload must be a JSON object.")
    if payload.get("action") not in _REVIEW_ACTIONS:
        return {"status": "ignored"}

    try:
        repository = payload["repository"]
        repo = repository["full_name"]
        pr_number = payload["number"]
        if (
            not isinstance(repo, str)
            or not repo.strip()
            or isinstance(pr_number, bool)
            or not isinstance(pr_number, int)
            or pr_number < 1
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Pull request payload must include repository.full_name and a positive number.",
        ) from None

    delivery_id = request.headers.get("X-GitHub-Delivery", "").strip()
    if not delivery_id:
        raise HTTPException(status_code=400, detail="X-GitHub-Delivery header is required.")
    if delivery_store.seen_or_add(delivery_id):
        return {"status": "duplicate"}

    background_tasks.add_task(
        _review_in_background,
        repo,
        pr_number,
        not settings.webhook_post_comments,
    )
    return {"status": "accepted"}
