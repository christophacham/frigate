"""Chat and LLM tool calling APIs."""

import asyncio
import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from frigate.api.api_util import api_error, api_ok
from frigate.api.auth import (
    allow_any_authenticated,
    get_allowed_cameras_for_filter,
    require_camera_access,
)
from frigate.api.chat_tools import (
    _embeddings_language,
    _execute_create_export,
    _execute_find_similar_objects,
    _execute_get_categorized_object_names,
    _execute_get_event_image,
    _execute_get_export_cases,
    _execute_get_live_context,
    _execute_get_profile_status,
    _execute_get_recap,
    _execute_search_objects,
    _execute_set_camera_state,
    _resolve_zones,
)
from frigate.api.chat_util import chunk_content, format_events_with_local_time
from frigate.api.defs.request.chat_body import (
    ChatCompletionRequest,
    ToolExecuteRequest,
    VLMMonitorRequest,
)
from frigate.api.defs.response.chat_response import (
    ChatCompletionResponse,
    ChatMessageResponse,
    ToolCall,
    ToolCallInvocation,
)
from frigate.api.defs.tags import Tags
from frigate.config import FrigateConfig
from frigate.genai.prompts import (
    build_chat_system_prompt,
    get_attribute_classifications,
    get_tool_definitions,
    get_write_tool_names,
    strip_tool_access,
)
from frigate.genai.utils import (
    build_assistant_message_for_conversation,
    parse_tool_calls_from_message,
)
from frigate.jobs.export import start_export_job  # noqa: F401
from frigate.jobs.vlm_watch import (
    MAX_WATCH_MINUTES,
    VLMWatchJob,
    get_vlm_watch_job,
    start_vlm_watch_job,
    stop_vlm_watch_job,
)
from frigate.util.file import get_event_thumbnail_bytes  # noqa: F401

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.chat])

TOOL_REJECTED_RESULT: dict[str, str] = {"error": "user_rejected"}

_SEARCH_OBJECT_KEYS = {
    "id",
    "camera",
    "label",
    "zones",
    "start_time_local",
    "end_time_local",
    "sub_label",
    "event_count",
}


def _emit_ndjson(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload).encode("utf-8") + b"\n"


def _get_chat_tools(config: FrigateConfig) -> tuple[bool, Any, list[dict[str, Any]]]:
    semantic_search_enabled = bool(getattr(config.semantic_search, "enabled", False))
    attribute_classifications = get_attribute_classifications(config)
    tools = get_tool_definitions(
        semantic_search_enabled=semantic_search_enabled,
        attribute_classifications=attribute_classifications,
        embeddings_language=_embeddings_language(config),
    )
    return semantic_search_enabled, attribute_classifications, tools


@router.get(
    "/chat/tools",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get available tools",
    description="Returns OpenAI-compatible tool definitions for function calling.",
)
def get_tools(request: Request) -> JSONResponse:
    _, _, tools = _get_chat_tools(request.app.frigate_config)
    return JSONResponse(content={"tools": tools})


@router.post(
    "/chat/execute",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Execute a tool",
    description="Execute a tool function call from an LLM.",
)
async def execute_tool(
    request: Request,
    body: ToolExecuteRequest = Body(...),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
) -> JSONResponse:
    tool_name = body.tool_name
    arguments = body.arguments
    logger.debug("Executing tool: %s with arguments: %s", tool_name, arguments)

    if tool_name == "search_objects":
        result = await _execute_search_objects(request, arguments, allowed_cameras)
        status = (
            500 if isinstance(result, dict) and result.get("success") is False else 200
        )
        return JSONResponse(content=result, status_code=status)
    if tool_name == "get_categorized_object_names":
        return JSONResponse(
            content=_execute_get_categorized_object_names(request, allowed_cameras)
        )
    if tool_name == "find_similar_objects":
        result = await _execute_find_similar_objects(
            request, arguments, allowed_cameras
        )
        return JSONResponse(
            content=result, status_code=200 if "error" not in result else 400
        )
    if tool_name == "set_camera_state":
        result = await _execute_set_camera_state(request, arguments)
        return JSONResponse(
            content=result, status_code=200 if result.get("success") else 400
        )

    return api_error(f"Unknown tool: {tool_name}", tool=tool_name)


def _can_cancel_watch_job(request: Request, job: VLMWatchJob) -> bool:
    """Admins can cancel any watch job; other users only jobs they started."""
    return (
        request.headers.get("remote-role", "viewer") == "admin"
        or request.headers.get("remote-user", "") == job.username
    )


def _launch_vlm_watch(
    request: Request,
    camera: str,
    condition: str,
    max_duration_minutes: int,
    labels: list[str],
    zones: list[str],
) -> tuple[str | None, str | None, int]:
    """Validate vision capability and start a VLM watch job."""
    genai_manager = request.app.genai_manager
    chat_client = genai_manager.chat_client
    if chat_client is None or not chat_client.supports_vision:
        return None, "VLM watch requires a chat model with vision support.", 400
    try:
        job_id = start_vlm_watch_job(
            camera=camera,
            condition=condition,
            max_duration_minutes=max_duration_minutes,
            config=request.app.frigate_config,
            frame_processor=request.app.detected_frames_processor,
            genai_manager=genai_manager,
            dispatcher=request.app.dispatcher,
            labels=labels,
            zones=zones,
            username=request.headers.get("remote-user", ""),
        )
    except RuntimeError as e:
        logger.exception("Failed to start VLM watch job: %s", e)
        return None, "Failed to start VLM watch job.", 409
    return job_id, None, 201


async def _execute_start_camera_watch(
    request: Request,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    camera = arguments.get("camera", "").strip()
    condition = arguments.get("condition", "").strip()
    max_duration_minutes = max(
        1, min(MAX_WATCH_MINUTES, int(arguments.get("max_duration_minutes", 60)))
    )
    labels = arguments.get("labels") or []
    zones = arguments.get("zones") or []

    if not camera or not condition:
        return {"error": "camera and condition are required."}
    for value in (labels, zones):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            return {"error": "labels and zones must be lists of strings."}

    config = request.app.frigate_config
    if camera not in config.cameras:
        return {"error": f"Camera '{camera}' not found."}

    await require_camera_access(camera, request=request)
    if zones:
        zones = _resolve_zones(zones, config, [camera])

    job_id, error, _ = _launch_vlm_watch(
        request, camera, condition, max_duration_minutes, labels, zones
    )
    if error:
        return {"error": error}

    return {
        "success": True,
        "job_id": job_id,
        "message": (
            f"Now watching '{camera}' for: {condition}. "
            f"You'll receive a notification when the condition is met (timeout: {max_duration_minutes} min)."
        ),
    }


def _execute_stop_camera_watch(request: Request) -> dict[str, Any]:
    job = get_vlm_watch_job()
    if job is not None and not _can_cancel_watch_job(request, job):
        return {"success": False, "message": "Not authorized to cancel this watch job."}
    if stop_vlm_watch_job():
        return {"success": True, "message": "Watch job cancelled."}
    return {"success": False, "message": "No active watch job to cancel."}


async def _execute_tool_internal(
    tool_name: str,
    arguments: dict[str, Any],
    request: Request,
    allowed_cameras: list[str],
) -> Any:
    """Execute a chat tool and return its plain data result."""
    async_handlers = {
        "search_objects": lambda: _execute_search_objects(
            request, arguments, allowed_cameras
        ),
        "find_similar_objects": lambda: _execute_find_similar_objects(
            request, arguments, allowed_cameras
        ),
        "set_camera_state": lambda: _execute_set_camera_state(request, arguments),
        "get_live_context": lambda: _execute_get_live_context(
            request, arguments.get("camera") or "", allowed_cameras
        ),
        "start_camera_watch": lambda: _execute_start_camera_watch(request, arguments),
        "create_export": lambda: _execute_create_export(
            request, arguments, allowed_cameras
        ),
        "get_event_image": lambda: _execute_get_event_image(
            request, arguments, allowed_cameras
        ),
    }
    sync_handlers = {
        "get_categorized_object_names": lambda: _execute_get_categorized_object_names(
            request, allowed_cameras
        ),
        "stop_camera_watch": lambda: _execute_stop_camera_watch(request),
        "get_profile_status": lambda: _execute_get_profile_status(request),
        "get_recap": lambda: _execute_get_recap(arguments, allowed_cameras),
        "get_export_cases": lambda: _execute_get_export_cases(allowed_cameras),
    }

    if tool_name in async_handlers:
        return await async_handlers[tool_name]()
    if tool_name in sync_handlers:
        return sync_handlers[tool_name]()

    logger.error(
        "Tool call failed: unknown tool %r. Arguments received: %s",
        tool_name,
        json.dumps(arguments),
    )
    return {"error": f"Unknown tool: {tool_name}"}


def _pending_tool_calls_from_tail(
    conversation: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Return the tool calls of a trailing assistant message, if any."""
    if not conversation:
        return None
    tail = conversation[-1]
    if tail.get("role") != "assistant" or not tail.get("tool_calls"):
        return None
    return parse_tool_calls_from_message(tail)


def _with_server_ids(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give each model tool call a unique server-generated id."""
    return [{**tc, "id": uuid.uuid4().hex[:9]} for tc in tool_calls]


def _tool_calls_awaiting_approval(
    pending_tool_calls: list[dict[str, Any]],
    body: ChatCompletionRequest,
    write_tools: set[str],
) -> list[dict[str, Any]]:
    """Return the write tool calls the user still has to decide on."""
    return [
        {
            "id": tc["id"],
            "name": tc["name"],
            "arguments": tc.get("arguments") or {},
        }
        for tc in pending_tool_calls
        if tc["name"] in write_tools and tc["id"] not in body.tool_decisions
    ]


def _rejection_message(tool_names: list[str]) -> dict[str, Any]:
    """User message telling the model a rejected call should not proceed."""
    names = ", ".join(name.replace("_", " ") for name in tool_names)
    return {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": (
                    f"I do not want to proceed with the {names} call. Ask me for "
                    "clarification or suggest adjustments instead of running it."
                ),
            }
        ],
    }


async def _execute_pending_tools(
    pending_tool_calls: list[dict[str, Any]],
    request: Request,
    allowed_cameras: list[str],
    decisions: dict[str, str] | None = None,
) -> tuple[list[ToolCall], list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute tool calls, honoring user approval decisions."""
    tool_calls_out: list[ToolCall] = []
    tool_results: list[dict[str, Any]] = []
    extra_messages: list[dict[str, Any]] = []
    rejected_tools: list[str] = []

    def _record(name: str, args: dict[str, Any], call_id: str, content: str) -> None:
        tool_calls_out.append(ToolCall(name=name, arguments=args, response=content))
        tool_results.append(
            {"role": "tool", "tool_call_id": call_id, "content": content}
        )

    for tool_call in pending_tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call.get("arguments") or {}
        tool_call_id = tool_call["id"]

        if decisions and decisions.get(tool_call_id) == "reject":
            logger.debug(
                "Tool %s (id: %s) was rejected by the user", tool_name, tool_call_id
            )
            rejected_tools.append(tool_name)
            _record(
                tool_name, tool_args, tool_call_id, json.dumps(TOOL_REJECTED_RESULT)
            )
            continue

        try:
            tool_result = await _execute_tool_internal(
                tool_name, tool_args, request, allowed_cameras
            )
            if isinstance(tool_result, dict) and tool_result.get("error"):
                logger.error(
                    "Tool call %s (id: %s) returned error: %s. Arguments: %s",
                    tool_name,
                    tool_call_id,
                    tool_result.get("error"),
                    json.dumps(tool_args),
                )
            if tool_name == "search_objects" and isinstance(tool_result, list):
                tool_result = [
                    {k: evt[k] for k in _SEARCH_OBJECT_KEYS if k in evt}
                    for evt in format_events_with_local_time(tool_result)
                    if isinstance(evt, dict)
                ]
            if isinstance(tool_result, dict) and "_image_url" in tool_result:
                image_url = tool_result.pop("_image_url")
                image_text = tool_result.pop("_image_text", None) or (
                    "Here is the current live image from camera "
                    f"'{tool_result.get('camera', 'unknown')}'."
                )
                extra_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": image_text},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                )

            result_content = (
                json.dumps(tool_result)
                if isinstance(tool_result, (dict, list))
                else (tool_result if isinstance(tool_result, str) else str(tool_result))
            )
            _record(tool_name, tool_args, tool_call_id, result_content)
        except Exception as e:
            logger.exception(
                "Error executing tool %s (id: %s): %s. Arguments: %s",
                tool_name,
                tool_call_id,
                e,
                json.dumps(tool_args),
            )
            _record(
                tool_name,
                tool_args,
                tool_call_id,
                json.dumps({"error": f"Tool execution failed: {str(e)}"}),
            )

    if rejected_tools:
        extra_messages.append(_rejection_message(rejected_tools))
    return tool_calls_out, tool_results, extra_messages


def _build_conversation(
    body: ChatCompletionRequest,
    config: FrigateConfig,
    allowed_cameras: list[str],
    semantic_search_enabled: bool,
    attribute_classifications: Any,
) -> list[dict[str, Any]]:
    conversation: list[dict[str, Any]] = []
    if not body.messages or body.messages[0].role != "system":
        conversation.append(
            {
                "role": "system",
                "content": build_chat_system_prompt(
                    config=config,
                    allowed_cameras=allowed_cameras,
                    semantic_search_enabled=semantic_search_enabled,
                    attribute_classifications=attribute_classifications,
                ),
            }
        )
    for msg in body.messages:
        msg_dict: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_call_id:
            msg_dict["tool_call_id"] = msg.tool_call_id
        if msg.name:
            msg_dict["name"] = msg.name
        if msg.tool_calls is not None:
            msg_dict["tool_calls"] = msg.tool_calls
        conversation.append(msg_dict)
    return conversation


def _chat_completion_json(
    content: str | None,
    finish_reason: str,
    tool_iterations: int,
    tool_calls: list[ToolCall],
    conversation: list[dict[str, Any]],
    *,
    reasoning: str | None = None,
    pending_invocations: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    return JSONResponse(
        content=ChatCompletionResponse(
            message=ChatMessageResponse(
                role="assistant",
                content=content,
                reasoning=reasoning,
                tool_calls=(
                    [ToolCallInvocation(**tc) for tc in pending_invocations]
                    if pending_invocations is not None
                    else None
                ),
            ),
            finish_reason=finish_reason,
            tool_iterations=tool_iterations,
            tool_calls=tool_calls,
            messages=list(conversation),
        ).model_dump()
    )


@router.post(
    "/chat/completion",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Chat completion with tool calling",
    description=(
        "Send a chat message to the configured GenAI provider with tool calling support. "
        "The LLM can call Frigate tools to answer questions about your cameras and events."
    ),
)
async def chat_completion(
    request: Request,
    body: ChatCompletionRequest = Body(...),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    genai_client = request.app.genai_manager.chat_client
    if not genai_client:
        return JSONResponse(
            content={
                "error": "GenAI is not configured. Please configure a GenAI provider in your Frigate config."
            },
            status_code=400,
        )

    config = request.app.frigate_config
    semantic_search_enabled, attribute_classifications, tools = _get_chat_tools(config)
    write_tools = get_write_tool_names(tools)
    llm_tools = strip_tool_access(tools) or None
    conversation = _build_conversation(
        body,
        config,
        allowed_cameras,
        semantic_search_enabled,
        attribute_classifications,
    )
    max_iterations = body.max_tool_iterations
    resume_pending = _pending_tool_calls_from_tail(conversation)

    if body.stream and hasattr(genai_client, "chat_with_tools_stream"):

        async def stream_body_llm():
            stream_iterations = 0
            pending = resume_pending

            def _emit_chain(extra: list[dict[str, Any]] | None = None) -> bytes:
                return _emit_ndjson(
                    {"type": "messages", "messages": conversation + (extra or [])}
                )

            while stream_iterations < max_iterations:
                if await request.is_disconnected():
                    return

                if pending is None:
                    async for kind, value in genai_client.chat_with_tools_stream(
                        messages=conversation,
                        tools=llm_tools,
                        tool_choice="auto",
                        enable_thinking=body.enable_thinking,
                    ):
                        if await request.is_disconnected():
                            return
                        if kind == "content_delta":
                            yield _emit_ndjson({"type": "content", "delta": value})
                        elif kind == "reasoning_delta":
                            yield _emit_ndjson({"type": "reasoning", "delta": value})
                        elif kind == "stats":
                            yield _emit_ndjson({"type": "stats", **value})
                        elif kind == "message":
                            if value.get("finish_reason") == "error":
                                yield _emit_ndjson(
                                    {
                                        "type": "error",
                                        "error": "An error occurred while processing your request.",
                                    }
                                )
                                return
                            if requested := value.get("tool_calls"):
                                requested = _with_server_ids(requested)
                                stream_iterations += 1
                                conversation.append(
                                    build_assistant_message_for_conversation(
                                        value.get("content"), requested
                                    )
                                )
                                pending = requested
                                break
                            yield _emit_chain(
                                [{"role": "assistant", "content": value.get("content")}]
                            )
                            yield _emit_ndjson({"type": "done"})
                            return
                    if pending is None:
                        break

                if awaiting := _tool_calls_awaiting_approval(
                    pending, body, write_tools
                ):
                    yield _emit_chain()
                    yield _emit_ndjson(
                        {"type": "approval_required", "tool_calls": awaiting}
                    )
                    yield _emit_ndjson({"type": "done"})
                    return

                if await request.is_disconnected():
                    return
                _, tool_results, extra_msgs = await _execute_pending_tools(
                    pending, request, allowed_cameras, decisions=body.tool_decisions
                )
                conversation.extend(tool_results)
                conversation.extend(extra_msgs)
                pending = None
                yield _emit_chain()

            yield _emit_chain()
            if stream_iterations >= max_iterations:
                logger.warning(
                    "Max tool iterations (%d) reached in chat stream", max_iterations
                )
                yield _emit_ndjson(
                    {
                        "type": "error",
                        "error": "I reached the maximum number of tool call iterations. Please try rephrasing your question.",
                    }
                )
            yield _emit_ndjson({"type": "done"})

        return StreamingResponse(
            stream_body_llm(),
            media_type="application/x-ndjson",
            headers={"X-Accel-Buffering": "no"},
        )

    tool_iterations = 0
    tool_calls: list[ToolCall] = []
    try:
        pending_tool_calls = resume_pending
        while tool_iterations < max_iterations:
            if pending_tool_calls is None:
                response = await asyncio.to_thread(
                    genai_client.chat_with_tools,
                    messages=conversation,
                    tools=llm_tools,
                    tool_choice="auto",
                    enable_thinking=body.enable_thinking,
                )
                if response.get("finish_reason") == "error":
                    logger.error("GenAI client returned an error")
                    return JSONResponse(
                        content={
                            "error": "An error occurred while processing your request."
                        },
                        status_code=500,
                    )

                pending_tool_calls = response.get("tool_calls")
                if pending_tool_calls:
                    pending_tool_calls = _with_server_ids(pending_tool_calls)
                conversation.append(
                    build_assistant_message_for_conversation(
                        response.get("content"), pending_tool_calls
                    )
                )

                if not pending_tool_calls:
                    final_content = response.get("content") or ""
                    if body.stream:
                        final_reasoning = response.get("reasoning")
                        chain = list(conversation)

                        async def stream_body() -> Any:
                            yield _emit_ndjson({"type": "messages", "messages": chain})
                            if final_reasoning:
                                yield _emit_ndjson(
                                    {"type": "reasoning", "delta": final_reasoning}
                                )
                            for part in chunk_content(final_content):
                                yield _emit_ndjson({"type": "content", "delta": part})
                            yield _emit_ndjson({"type": "done"})

                        return StreamingResponse(
                            stream_body(), media_type="application/x-ndjson"
                        )

                    return _chat_completion_json(
                        final_content,
                        response.get("finish_reason", "stop"),
                        tool_iterations,
                        tool_calls,
                        conversation,
                        reasoning=response.get("reasoning"),
                    )

                tool_iterations += 1

            if awaiting := _tool_calls_awaiting_approval(
                pending_tool_calls, body, write_tools
            ):
                return _chat_completion_json(
                    None,
                    "approval_required",
                    tool_iterations,
                    tool_calls,
                    conversation,
                    pending_invocations=awaiting,
                )

            executed_calls, tool_results, extra_msgs = await _execute_pending_tools(
                pending_tool_calls,
                request,
                allowed_cameras,
                decisions=body.tool_decisions,
            )
            tool_calls.extend(executed_calls)
            conversation.extend(tool_results)
            conversation.extend(extra_msgs)
            pending_tool_calls = None

        logger.warning(
            "Max tool iterations (%d) reached. Returning partial response",
            max_iterations,
        )
        return _chat_completion_json(
            "I reached the maximum number of tool call iterations. Please try rephrasing your question.",
            "length",
            tool_iterations,
            tool_calls,
            conversation,
        )
    except Exception as e:
        logger.exception("Error in chat completion: %s", e)
        return JSONResponse(
            content={"error": "An error occurred while processing your request."},
            status_code=500,
        )


@router.post(
    "/vlm/monitor",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Start a VLM watch job",
    description=(
        "Start monitoring a camera with the vision provider. "
        "The VLM analyzes live frames until the specified condition is met, "
        "then sends a notification. Only one watch job can run at a time."
    ),
)
async def start_vlm_monitor(request: Request, body: VLMMonitorRequest) -> JSONResponse:
    if body.camera not in request.app.frigate_config.cameras:
        return api_error(f"Camera '{body.camera}' not found.", 404)

    await require_camera_access(body.camera, request=request)

    job_id, error, status_code = _launch_vlm_watch(
        request,
        body.camera,
        body.condition,
        body.max_duration_minutes,
        body.labels,
        body.zones,
    )
    if error:
        return api_error(error, status_code)
    return api_ok(status_code=201, job_id=job_id)


@router.get(
    "/vlm/monitor",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get current VLM watch job",
    description="Returns the current (or most recently completed) VLM watch job.",
)
async def get_vlm_monitor(request: Request) -> JSONResponse:
    job = get_vlm_watch_job()
    if job is None:
        return JSONResponse(content={"active": False})

    role = request.headers.get("remote-role", "viewer")
    username = request.headers.get("remote-user", "")
    if role != "admin" and username != job.username:
        try:
            await require_camera_access(job.camera, request=request)
        except HTTPException:
            return JSONResponse(content={"active": False})

    return JSONResponse(content={"active": True, **job.to_dict()})


@router.delete(
    "/vlm/monitor",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Cancel the current VLM watch job",
    description="Cancels the running watch job if one exists.",
)
async def cancel_vlm_monitor(request: Request) -> JSONResponse:
    job = get_vlm_watch_job()
    if job is None:
        return api_error("No active watch job to cancel.", 404)
    if not _can_cancel_watch_job(request, job):
        return api_error("Not authorized to cancel this watch job.", 403)
    if not stop_vlm_watch_job():
        return api_error("No active watch job to cancel.", 404)
    return api_ok()
