"""External API Gateway: OpenAI-compatible (/v1/*) + Native REST (/api/v1/*).

All inference jobs, image generations, and custom ComfyUI workflows are enqueued
into the central PostgreSQL database via ``database.Session`` and dispatched through
the central dynamic scheduler to host agents. No parallel queue exists here."""
from fastapi import APIRouter

from . import anthropic_compat, openai_compat, rest_v1

router = APIRouter()
router.include_router(rest_v1.router)
router.include_router(openai_compat.router)
router.include_router(anthropic_compat.router)
