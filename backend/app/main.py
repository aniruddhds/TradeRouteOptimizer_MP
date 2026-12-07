from contextlib import asynccontextmanager
import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from .elevation import ElevationError
from .online_agent import EXACT_SEARCH_STOP_LIMIT, OnlinePPOAgent, make_agent
from .route_service import (
    MAX_EXHAUSTIVE_ROUTE_STOPS,
    enumerate_route_options,
    evaluate_route,
    traditional_stop_order,
)
from .schemas import (
    CompareResponse,
    EmissionAssumptions,
    HealthResponse,
    ModelMetricsResponse,
    RouteRequest,
)
from .tomtom_routing import CalculatedRoute, Leg, TomTomError, TomTomRoutingClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_ROOT / ".env", override=False)

EMISSION_NOTE = (
    "Estimated from 2.68 kg CO2/km, normalized payload, vehicle mass, and "
    "sampled uphill/downhill profiles. Elevation uses Open-Meteo's 90 m "
    "Copernicus DEM; grade energy and vehicle efficiency are approximate."
)
TRAINING_HISTORY_PATH = BACKEND_ROOT.parent / "TrainedModel" / "drl_scratch_history.json"
TRAFFIC_PROFILE_PATH = BACKEND_ROOT.parent / "TrainedModel" / "traffic_mult.json"


def _scale_leg_duration(leg: Leg, multiplier: float) -> Leg:
    return Leg(
        distance_km=leg.distance_km,
        duration_min=leg.duration_min * multiplier,
        ascent_m=leg.ascent_m,
        descent_m=leg.descent_m,
        geometry=leg.geometry,
    )


def _scale_traffic_matrix(
    legs: dict[tuple[str, str], Leg], multiplier: float
) -> dict[tuple[str, str], Leg]:
    return {
        key: _scale_leg_duration(leg, multiplier) for key, leg in legs.items()
    }


def _scale_route_durations(legs: list[Leg], multiplier: float) -> list[Leg]:
    return [_scale_leg_duration(leg, multiplier) for leg in legs]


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


@app.get("/api/model/metrics", response_model=ModelMetricsResponse)
def model_metrics(request: Request) -> ModelMetricsResponse:
    agent: OnlinePPOAgent | None = getattr(request.app.state, "optimizer", None)
    try:
        with TRAINING_HISTORY_PATH.open(encoding="utf-8") as file:
            training_history = json.load(file)
        with TRAFFIC_PROFILE_PATH.open(encoding="utf-8") as file:
            traffic_data = json.load(file)
        return ModelMetricsResponse(
            model_loaded=agent is not None,
            model_checkpoint=str(agent.checkpoint_path) if agent else None,
            training_updates=agent.training_updates if agent else 0,
            training_history=training_history,
            traffic_profile=[
                {"hour": int(hour), "multiplier": multiplier}
                for hour, multiplier in sorted(
                    traffic_data.items(), key=lambda entry: int(entry[0])
                )
            ],
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError, ValidationError) as error:
        raise HTTPException(
            status_code=503,
            detail=f"Model training or traffic telemetry is unavailable: {error}",
        ) from error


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
        matrix = _scale_traffic_matrix(
            routing_client.compute_matrix(route_request),
            route_request.traffic_multiplier,
        )
        baseline_stops = traditional_stop_order(route_request, matrix)
        baseline_stop_ids = [stop.id for stop in baseline_stops]
        stop_ids = agent.optimize(
            route_request,
            matrix,
            route_request.lambda_weight,
            baseline_stop_ids,
        )
        baseline_route = routing_client.compute_route(route_request, baseline_stops)
        baseline_route = CalculatedRoute(
            legs=_scale_route_durations(
                baseline_route.legs, route_request.traffic_multiplier
            ),
            geometry=baseline_route.geometry,
        )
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
            optimized_route = CalculatedRoute(
                legs=_scale_route_durations(
                    optimized_route.legs, route_request.traffic_multiplier
                ),
                geometry=optimized_route.geometry,
            )
    except (TomTomError, ElevationError) as error:
        raise HTTPException(
            status_code=502,
            detail=f"Live routing or elevation calculation failed: {error}",
        ) from error

    baseline_result = evaluate_route(
        "Traditional route (nearest stop + delivery windows)",
        baseline_stops,
        route_request,
        baseline_route,
    )
    route_options = enumerate_route_options(
        route_request,
        matrix,
        baseline_result.co2_kg,
        route_request.lambda_weight,
    )
    optimized_result = None
    optimization_failure_reasons = []
    if optimized_stops is not None and optimized_route is not None:
        candidate_result = evaluate_route(
            "Online PPO route",
            optimized_stops,
            route_request,
            optimized_route,
        )
        if candidate_result.co2_kg >= baseline_result.co2_kg:
            optimization_failure_reasons.append(
                f"Estimated CO₂ was not lower than the traditional route "
                f"({candidate_result.co2_kg:.2f} kg vs "
                f"{baseline_result.co2_kg:.2f} kg)."
            )
        late_stops = [
            stop.name for stop in candidate_result.sequence if not stop.on_time
        ]
        if late_stops:
            delivery_label = "delivery" if len(late_stops) == 1 else "deliveries"
            optimization_failure_reasons.append(
                f"{len(late_stops)} {delivery_label} missed their time windows: "
                f"{', '.join(late_stops)}."
            )
        total_load = sum(stop.load_kg for stop in route_request.stops)
        if candidate_result.capacity_violations:
            optimization_failure_reasons.append(
                f"Total delivery load ({total_load:g} kg) exceeds vehicle "
                f"capacity ({route_request.vehicle.capacity_kg:g} kg)."
            )
        if not optimization_failure_reasons:
            optimized_result = candidate_result
    else:
        total_load = sum(stop.load_kg for stop in route_request.stops)
        if total_load > route_request.vehicle.capacity_kg:
            optimization_failure_reasons.append(
                f"Total delivery load ({total_load:g} kg) exceeds vehicle "
                f"capacity ({route_request.vehicle.capacity_kg:g} kg)."
            )
        else:
            optimization_failure_reasons.append(
                "PPO search found no stop order with lower estimated CO₂ than "
                "the traditional route while meeting every delivery window and "
                "vehicle capacity."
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
            f"rewards for every request. {search_status}"
        ),
        baseline=baseline_result,
        optimized=optimized_result,
        route_options=route_options,
        route_options_complete=(
            len(route_request.stops) <= MAX_EXHAUSTIVE_ROUTE_STOPS
        ),
        optimization_failure_reasons=optimization_failure_reasons,
        lambda_weight=route_request.lambda_weight,
        traffic_multiplier=route_request.traffic_multiplier,
        agent_training_updates=agent.training_updates,
        emission_assumptions=EmissionAssumptions(
            kg_co2_per_km=2.68,
            note=EMISSION_NOTE,
        ),
    )
