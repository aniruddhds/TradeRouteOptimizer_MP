from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .online_agent import EXACT_SEARCH_STOP_LIMIT, OnlinePPOAgent, make_agent
from .route_service import evaluate_route, traditional_stop_order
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
        baseline_stops = traditional_stop_order(route_request, matrix)
        baseline_stop_ids = [stop.id for stop in baseline_stops]
        stop_ids = agent.optimize(
            route_request,
            {
                key: (leg.distance_km, leg.duration_min)
                for key, leg in matrix.items()
            },
            route_request.lambda_weight,
            baseline_stop_ids,
        )
        baseline_route = routing_client.compute_route(route_request, baseline_stops)
        optimized_stops = None
        optimized_route = None
        if stop_ids is not None:
            expected_ids = {stop.id for stop in route_request.stops}
            if len(stop_ids) != len(expected_ids) or set(stop_ids) != expected_ids:
                raise RuntimeError(
                    "The PPO agent did not return every request stop exactly once."
                )
            stops_by_id = {stop.id: stop for stop in route_request.stops}
            optimized_stops = [stops_by_id[stop_id] for stop_id in stop_ids]
            optimized_route = routing_client.compute_route(
                route_request, optimized_stops
            )
    except TomTomError as error:
        raise HTTPException(
            status_code=502, detail=f"Live TomTom route calculation failed: {error}"
        ) from error

    baseline_result = evaluate_route(
        "Traditional route (nearest stop + delivery windows)",
        baseline_stops,
        route_request,
        baseline_route,
    )
    optimized_result = None
    if optimized_stops is not None and optimized_route is not None:
        candidate_result = evaluate_route(
            "Online PPO route",
            optimized_stops,
            route_request,
            optimized_route,
        )
        if (
            candidate_result.co2_kg < baseline_result.co2_kg
            and candidate_result.on_time_rate == 1
            and candidate_result.capacity_violations == 0
        ):
            optimized_result = candidate_result

    lower_emission_status = (
        "A reward-trained PPO candidate passed final TomTom validation: it has "
        "lower estimated CO2, meets every delivery window, and is within vehicle "
        "capacity."
        if optimized_result is not None
        else "No PPO route passed the lower-CO2, all-deliveries-on-time, and vehicle "
        "capacity requirements. Only the traditional route is shown."
    )
    search_status = (
        "Search method: exact through 10 stops."
        if len(route_request.stops) <= EXACT_SEARCH_STOP_LIMIT
        else "Search method: bounded beam search; global optimality is not guaranteed."
    )

    return CompareResponse(
        mode="trained",
        model_status=(
            "Traditional route uses nearest-stop ordering while respecting delivery "
            "windows. Online PPO trains on live TomTom travel-time and emissions "
            f"rewards for every request. {search_status} {lower_emission_status}"
        ),
        baseline=baseline_result,
        optimized=optimized_result,
        lambda_weight=route_request.lambda_weight,
        agent_training_updates=agent.training_updates,
        emission_assumptions=EmissionAssumptions(
            kg_co2_per_km=2.68,
            note=EMISSION_NOTE,
        ),
    )
