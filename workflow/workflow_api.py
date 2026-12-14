"""FastAPI entry point for the Homework 8 ticket workflow."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import re
from typing import Any, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool

from workflow import ALLOWED_DEPARTMENTS, TicketWorkflow


class WorkflowResponse(BaseModel):
    ticket_id: int | None
    workflow_record_id: str
    terminal_status: Literal[
        "summary_ready_for_review",
        "input_rejected",
        "workflow_failed",
    ]
    recommended_department: str | None
    class_scores: dict[str, float] | None
    requires_routing_review: bool
    human_reviewed_route: str | None
    ticket_body: str | None
    ticket_summary: dict[str, Any] | None
    retrieved_evidence: list[dict[str, Any]]
    trace_id: str | None
    error: str | None


class RoutingReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    human_reviewed_route: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.workflow = TicketWorkflow()
    try:
        yield
    finally:
        app.state.workflow.trace_logger.close()


app = FastAPI(
    title="Homework 8 Ticket Workflow API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return process readiness without exposing dependency details."""
    return {"status": "healthy"}


@app.post("/tickets/process", response_model=WorkflowResponse)
async def process_ticket(request: Request) -> dict[str, Any]:
    """Pass the raw JSON value to the workflow for contract validation."""
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        payload = None

    return await run_in_threadpool(
        app.state.workflow.process_ticket,
        payload,
    )


@app.get("/tickets", response_model=list[WorkflowResponse])
async def list_tickets(
    requires_routing_review: bool | None = Query(default=None),
    department: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    """List saved records, optionally filtering by review state and route."""
    if department is not None and department not in ALLOWED_DEPARTMENTS:
        raise HTTPException(status_code=422, detail="Invalid department.")

    records = await run_in_threadpool(
        app.state.workflow.record_store.list_records,
    )

    if requires_routing_review is not None:
        records = [
            record for record in records
            if record["requires_routing_review"] is requires_routing_review
        ]

    if department is not None:
        records = [
            record for record in records
            if (
                record["human_reviewed_route"]
                if record["human_reviewed_route"] is not None
                else record["recommended_department"]
            ) == department
        ]

    return records


def _apply_routing_review(
    workflow_record_id: str,
    human_reviewed_route: str,
) -> dict[str, Any]:
    """Validate a single review and delegate the update to the supplied store.

    The store uses a process-local lock for individual operations, but this
    API-level eligibility check and the subsequent update are not atomic.
    """
    store = app.state.workflow.record_store

    try:
        record = store.get_record(workflow_record_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Workflow record not found.") from None
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid workflow record ID.") from None

    if (
        record["terminal_status"] != "summary_ready_for_review"
        or record["requires_routing_review"] is not True
        or record["human_reviewed_route"] is not None
    ):
        raise HTTPException(
            status_code=409,
            detail="This workflow record is not eligible for routing review.",
        )

    try:
        return store.update_routing_review(
            workflow_record_id,
            human_reviewed_route,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Workflow record not found.") from None
    except ValueError:
        raise HTTPException(
            status_code=409,
            detail="This workflow record cannot be updated.",
        ) from None


@app.post(
    "/tickets/{workflow_record_id}/routing-review",
    response_model=WorkflowResponse,
)
async def apply_routing_review(
    workflow_record_id: str,
    review: RoutingReviewRequest,
) -> dict[str, Any]:
    """Apply one human route to a saved ticket requiring routing review."""
    try:
        UUID(workflow_record_id)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="workflow_record_id must be a valid UUID.",
        ) from None

    if review.human_reviewed_route not in ALLOWED_DEPARTMENTS:
        raise HTTPException(
            status_code=422,
            detail="human_reviewed_route must be an allowed department.",
        )

    return await run_in_threadpool(
        _apply_routing_review,
        workflow_record_id,
        review.human_reviewed_route,
    )


# --------------------------------------------------
# Operational monitoring
# --------------------------------------------------

# Require UTC timestamps, including a timezone marker (Z).
_UTC_TIMESTAMP = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$"
)


def _parse_utc_timestamp(value: str) -> datetime:
    if not _UTC_TIMESTAMP.fullmatch(value):
        raise ValueError("Timestamp must be UTC ISO 8601 ending in Z.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Invalid UTC timestamp.") from error
    return parsed.astimezone(timezone.utc)


def _time_window(
    start: str | None,
    end: str | None,
) -> tuple[datetime | None, datetime | None]:
    try:
        start_time = _parse_utc_timestamp(start) if start is not None else None
        end_time = _parse_utc_timestamp(end) if end is not None else None
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None

    if start_time is not None and end_time is not None and start_time > end_time:
        raise HTTPException(status_code=422, detail="start must not be after end.")
    return start_time, end_time


def _in_window(
    timestamp: str,
    start: datetime | None,
    end: datetime | None,
) -> bool:
    event_time = _parse_utc_timestamp(timestamp)
    return (start is None or event_time >= start) and (end is None or event_time <= end)


def _read_monitoring_events() -> list[dict[str, Any]]:
    """Read the existing JSONL trace log without changing TraceLogger."""
    log_path = app.state.workflow.trace_logger.log_path
    events = []
    with log_path.open(encoding="utf-8") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in trace log at line {line_number}."
                ) from error
            if not isinstance(event, dict):
                raise ValueError(f"Trace log line {line_number} is not an object.")
            events.append(event)
    return events


def _completed_events(
    start: datetime | None,
    end: datetime | None,
) -> list[dict[str, Any]]:
    return [
        event
        for event in _read_monitoring_events()
        if event.get("event") == "workflow_completed"
        and _in_window(event["timestamp"], start, end)
    ]


def _metric_result(
    metric_name: str,
    value: float | None,
    unit: str,
    record_count: int,
) -> dict[str, Any]:
    return {
        "metric_name": metric_name,
        "value": round(value, 2) if value is not None else None,
        "unit": unit,
        "record_count": record_count,
    }


def _calculate_metric(
    metric_name: str,
    start: datetime | None,
    end: datetime | None,
) -> dict[str, Any]:
    completed = _completed_events(start, end)

    if metric_name == "average_workflow_duration":
        durations = [float(event["elapsed_ms"]) for event in completed]
        value = sum(durations) / len(durations) if durations else None
        return _metric_result(metric_name, value, "ms", len(durations))

    if metric_name == "workflow_failure_rate":
        valid = [
            event for event in completed
            if event["terminal_status"] in (
                "summary_ready_for_review", "workflow_failed"
            )
        ]
        failures = sum(
            event["terminal_status"] == "workflow_failed" for event in valid
        )
        value = 100 * failures / len(valid) if valid else None
        return _metric_result(metric_name, value, "percent", len(valid))

    if metric_name == "pending_routing_review_rate":
        # Records do not store completion timestamps. Join them to trace events.
        # The timestamp window selects when a ticket completed, while the review
        # flag reflects its CURRENT state (not historical state at that time).
        completed_trace_ids = {
            event["trace_id"] for event in completed
            if event["terminal_status"] == "summary_ready_for_review"
        }
        records = app.state.workflow.record_store.list_records()
        successful = [
            record for record in records
            if record["terminal_status"] == "summary_ready_for_review"
            and record["trace_id"] in completed_trace_ids
        ]
        pending = sum(
            record["requires_routing_review"] is True for record in successful
        )
        value = 100 * pending / len(successful) if successful else None
        return _metric_result(metric_name, value, "percent", len(successful))

    # Only the three Task 5 metrics are supported.
    raise HTTPException(status_code=404, detail="Unknown metric name.")


@app.get("/ops/traces", response_model=list[dict[str, Any]])
async def get_traces(trace_id: str = Query(..., min_length=1)) -> list[dict[str, Any]]:
    """Return the selected workflow's trace events in recorded order."""
    return await run_in_threadpool(app.state.workflow.trace_logger.read_trace, trace_id)


@app.get("/ops/metrics/{metric_name}")
async def get_metric(
    metric_name: str,
    start: str | None = Query(default=None),
    end: str | None = Query(default=None),
) -> dict[str, Any]:
    """Calculate a Task 5 metric from existing traces and saved results."""
    if metric_name not in {
        "average_workflow_duration",
        "workflow_failure_rate",
        "pending_routing_review_rate",
    }:
        raise HTTPException(status_code=404, detail="Unknown metric name.")

    start_time, end_time = _time_window(start, end)
    return await run_in_threadpool(_calculate_metric, metric_name, start_time, end_time)
