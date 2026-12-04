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


