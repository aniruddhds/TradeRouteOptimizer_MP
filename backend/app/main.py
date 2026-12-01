from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .online_agent import OnlinePPOAgent, make_agent
from .route_service import evaluate_route
from .schemas import (
    CompareResponse,
    EmissionAssumptions,
    HealthResponse,
    RouteRequest,
)
from .tomtom_routing import TomTomError, TomTomRoutingClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_ROOT / ".env", override=False)

EMISSION_NOTE = (
    "Estimated with the training model's 2.68 kg CO2/km factor and normalized "
    "vehicle payload; actual vehicle-specific emissions may differ."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.optimizer = make_agent()
    app.state.routing_client = TomTomRoutingClient()
    yield


app = FastAPI(title="Trade Route Optimizer API", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    agent = getattr(request.app.state, "optimizer", None)
    routing_client = getattr(request.app.state, "routing_client", None)
    checkpoint_path = getattr(agent, "checkpoint_path", None)
    return HealthResponse(
        status="ok",
        model_loaded=agent is not None,
        model_checkpoint=str(checkpoint_path) if checkpoint_path else None,
        live_routing_available=bool(
            routing_client is not None and routing_client.configured
        ),
    )


@app.post("/api/routes/compare", response_model=CompareResponse)
def compare_routes(route_request: RouteRequest, request: Request) -> CompareResponse:
    agent: OnlinePPOAgent | None = getattr(request.app.state, "optimizer", None)
    routing_client: TomTomRoutingClient | None = getattr(
        request.app.state, "routing_client", None
    )
    if agent is None:
        raise HTTPException(status_code=503, detail="The trained PPO agent is unavailable.")
    if routing_client is None or not routing_client.configured:
        raise HTTPException(
            status_code=503,
            detail=(
                "Live routing is not configured. Set TOMTOM_API_KEY in backend/.env."
            ),
        )

    try:
        matrix = routing_client.compute_matrix(route_request)
        stop_ids = agent.optimize(
            route_request,
            {
                key: (leg.distance_km, leg.duration_min)
                for key, leg in matrix.items()
            },
            route_request.lambda_weight,
        )
        expected_ids = {stop.id for stop in route_request.stops}
        if len(stop_ids) != len(expected_ids) or set(stop_ids) != expected_ids:
            raise RuntimeError("The PPO agent did not return every request stop exactly once.")

        stops_by_id = {stop.id: stop for stop in route_request.stops}
        optimized_stops = [stops_by_id[stop_id] for stop_id in stop_ids]
        baseline_route = routing_client.compute_route(
            route_request, route_request.stops
        )
        optimized_route = routing_client.compute_route(
            route_request, optimized_stops
        )
    except TomTomError as error:
        raise HTTPException(
            status_code=502, detail=f"Live TomTom route calculation failed: {error}"
        ) from error

    return CompareResponse(
        mode="trained",
        model_status=(
            "The PPO agent used live TomTom traffic, optimized the selected stops, "
            "and updated its policy using the configured reward."
        ),
        baseline=evaluate_route(
            "Baseline (selected order)", route_request.stops, route_request, baseline_route
        ),
        optimized=evaluate_route(
            "Online PPO route", optimized_stops, route_request, optimized_route
        ),
        lambda_weight=route_request.lambda_weight,
        agent_training_updates=agent.training_updates,
        emission_assumptions=EmissionAssumptions(
            kg_co2_per_km=2.68,
            note=EMISSION_NOTE,
        ),
    )
