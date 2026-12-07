# FastAPI backend

The backend runs the supplied Stable-Baselines3 PPO checkpoint
`TrainedModel/drl_scratch_lam2.0` and uses its per-stop actor weights to
initialize a compatible PPO agent. For every submitted route, the agent samples
episodes from the selected stops and TomTom's live traffic-aware route matrix,
updates its policy using
`reward = -(CO2 + lambda_weight * time + deadline/capacity penalties)`, then
searches for a lower-emission feasible route. Search is exact through 10 stops;
for 11–25 stops it uses a 512-state diverse beam search along with PPO samples.
The comparison response also enumerates and ranks every stop order for requests
with up to 6 stops (720 orders), using estimated CO2 plus λ-weighted route time.
It marks the best balanced and lowest-CO2 feasible orders; for larger requests,
the response indicates that the full order listing is unavailable while the PPO
optimizer continues using its configured search.
The default time weight is `2.0`; users can tune it in the planner. Updated
actor/critic and optimizer state is persisted under `backend/.agent_state/` and
does not overwrite the supplied checkpoint.

`GET /api/model/metrics` serves the supplied PPO training history and hourly
traffic multipliers to the Model & Simulation page. Route comparison requests
accept `traffic_multiplier` from `0.5` to `2.5` (default `1.0`); this scales
live traffic-aware travel durations for scenario analysis and does not change
road distance or the emission model's base assumptions.

The agent only receives stops submitted in the request. The LPG, last-mile, and
traffic datasets are not used as route templates or to fill in locations.
Live TomTom traffic comes from TomTom's Routing API (`traffic=true`), using the
same API key as route calculations.
Each request samples 128 PPO route candidates before updating the policy.

## Configure and run

From the repository root in PowerShell:

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
if (-not (Test-Path backend\.env)) { Copy-Item backend\.env.example backend\.env }
```

Set `TOMTOM_API_KEY` in `backend\.env` using the key from your TomTom Developer
account. The backend uses that single key for TomTom Routing and Batch Routing;
the route requests include TomTom live traffic. Do not put the key in frontend
environment variables or commit it. The model path defaults to the provided
λ=2.0 checkpoint and can be overridden with `ROUTE_MODEL_PATH`.

```env
TOMTOM_API_KEY=your_tomtom_api_key
```

Run both the API and frontend together from the repository root:

```powershell
npm run dev
```

The app is at `http://localhost:5173`, and the API is at
`http://localhost:8000`. The planner starts with no preset route; enter the
depot and stops, coordinates, loads, time windows, vehicle, and departure time.

Run backend tests from the repository root:

```powershell
python -m unittest discover -s backend\tests
```

## Routing and emissions

`POST /api/routes/compare` requests live traffic-aware pairwise route costs
through TomTom's synchronous Batch Routing API, then requests road geometry
for both routes from TomTom's Calculate Route API. The traditional baseline
greedily chooses the nearest stop that can still meet its delivery-window end,
using the live matrix from the depot and subsequent stops; if no remaining stop
can meet its window, it chooses the nearest remaining stop. The optimizer
minimizes the configured CO2-plus-time reward subject to a strict CO2 improvement
over the traditional baseline, all delivery windows, and vehicle capacity. For
up to 10 stops, branch-and-bound search finds the best route under the live
matrix and configured reward. For 11–25 stops, the bounded beam search explores
up to 512 partial routes per layer and does not guarantee a global optimum. The
final TomTom route is checked again against those requirements. If no candidate
passes, the API returns `optimized: null` and shows only the traditional route;
it never falls back to a worse PPO route. Both routes use the same
`TOMTOM_API_KEY`. The comparison returns distance, traffic-aware duration,
delivery-window results, and road geometry for both. Synchronous batches allow
up to 100 route calculations; a route with many stops may need multiple batches
and consume the corresponding API quota.

For requests with up to 6 stops, every ranked stop order includes its stitched
pairwise road geometry. The map draws rank 1 in green and rank 2 in red. When
full order enumeration is unavailable, the map continues to show the traditional
route in red and any qualifying PPO route in green.

Emissions use the same training metric as the supplied model: `2.68 kg
CO2/km`, scaled by normalized remaining payload (`1 + 0.5 * load_fraction`),
then adjusted for sampled ascent and descent on each road leg. TomTom route
polylines are sampled every 500 m and looked up through Open-Meteo's Elevation
API (Copernicus GLO-90, 90 m resolution); coordinates are sent to both routing
and elevation providers. The approximate grade-energy model assumes a 2,500 kg
van, 4,500 kg small truck, or 3,000 kg EV van; diesel drivetrain efficiency
and grid intensity are estimates, and descent recovery is capped at 20% of
flat-road emissions. Open-Meteo elevation calls must succeed for a comparison;
the API reports a 502 error instead of silently treating missing elevations as
flat roads. Elevation data attribution: Open-Meteo and Copernicus DEM.

This is not a vehicle-specific measured emission factor. The reward also
subtracts 100 per missed delivery window and 100 when total delivered load
exceeds vehicle capacity.

Live routing requires a configured TomTom API key with access to Routing and
Batch Routing. Without it, `/api/health` reports `live_routing_available:
false` and route comparison returns HTTP 503; the API does not silently
substitute synthetic traffic or a canned route.
