from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from routing_service import DependencyUnavailable, RoutingService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.routing_service = RoutingService()
    yield


app = FastAPI(title="Ticket Routing API",lifespan=lifespan)


class RouteRequest(BaseModel):
    ticket_body: str

    @field_validator("ticket_body")
    @classmethod
    def validate_ticket_body(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "ticket_body must contain at least one "
                "non-whitespace character."
            )

        return value


class RouteResponse(BaseModel):
    ticket_body: str
    recommended_department: str
    class_scores: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    result = app.state.routing_service.health_check()

    if result["status"] != "ok":
        raise HTTPException(
            status_code=503,
            detail=result["message"]
        )

    return result


@app.post("/route", response_model=RouteResponse)
def route_ticket(request: RouteRequest) -> RouteResponse:

    try:
        result = app.state.routing_service.route_ticket(
            request.ticket_body
        )

        return RouteResponse(**result)

    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while routing the ticket.",
        ) from exc