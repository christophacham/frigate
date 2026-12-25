"""Notice APIs."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from frigate.api.api_util import api_error, api_ok
from frigate.api.auth import require_role
from frigate.api.defs.tags import Tags

router = APIRouter(tags=[Tags.notices], dependencies=[Depends(require_role(["admin"]))])


class NoticeIdBody(BaseModel):
    id: str = Field(title="Notice or check row id")


def _notice_action(found: bool, message: str) -> JSONResponse:
    if not found:
        return api_error("Notice not found", 404)
    return api_ok(message)


@router.get("/notices")
def get_notices(request: Request, include_hidden: bool = False) -> JSONResponse:
    """Get notices, most severe first.

    Args:
        include_hidden: Also return acknowledged and muted notices, for the
            hidden list

    Returns:
        The notices
    """
    return JSONResponse(
        content=request.app.notice_registry.active(include_hidden=include_hidden)
    )


@router.get("/notices/stats")
def get_notice_stats(request: Request) -> JSONResponse:
    """Get lifetime occurrence counts per notice kind."""
    return JSONResponse(content=request.app.notice_registry.stats())


@router.get("/notices/muted_checks")
def get_muted_checks(request: Request) -> JSONResponse:
    """Get the muted config and stream check rows, newest first."""
    return JSONResponse(content=request.app.notice_registry.muted_checks())


@router.delete("/notices/hidden")
def unhide_all_notices(request: Request) -> JSONResponse:
    """Show every acknowledged and muted notice and check row again."""
    request.app.notice_registry.unhide_all()
    return api_ok("Notices shown again")


# the id goes in the body because nginx merges slashes and resolves dot segments
# in the path after decoding it
@router.post("/notices/acknowledge")
def acknowledge_notice(request: Request, body: NoticeIdBody) -> JSONResponse:
    """Hide a notice until it happens again.

    Config and stream check rows and the update notice never repeat, so they
    can only be muted.
    """
    return _notice_action(
        request.app.notice_registry.acknowledge(body.id), "Notice acknowledged"
    )


@router.post("/notices/mute")
def mute_notice(request: Request, body: NoticeIdBody) -> JSONResponse:
    """Hide a notice or a config or stream check row for good."""
    return _notice_action(request.app.notice_registry.mute(body.id), "Notice muted")


@router.post("/notices/unhide")
def unhide_notice(request: Request, body: NoticeIdBody) -> JSONResponse:
    """Show an acknowledged or muted notice or check row again."""
    return _notice_action(
        request.app.notice_registry.unhide(body.id), "Notice shown again"
    )
