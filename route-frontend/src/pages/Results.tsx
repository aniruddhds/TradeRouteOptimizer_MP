import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import RouteMap from "../components/RouteMap";
import type { CompareResponse, RouteRequest, RouteResult } from "../types/route";

const BASE_COLOR = "#dc2626";
const OPT_COLOR = "#16a34a";

// Improvement for lower-is-better metrics: (Baseline - Optimized) / Baseline × 100.
// Negative values mean the optimized route is worse; shown honestly.
const improvement = (base: number, opt: number) => (base === 0 ? null : ((base - opt) / base) * 100);
const fmtPct = (v: number | null) => (v === null ? "n/a" : `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`);

const METRICS: { key: keyof RouteResult; label: string; lowerIsBetter: boolean; digits: number }[] = [
  { key: "total_distance_km", label: "Total distance (km)", lowerIsBetter: true, digits: 2 },
  { key: "total_time_min", label: "Total route time (min)", lowerIsBetter: true, digits: 1 },
  { key: "co2_kg", label: "Estimated CO₂ (kg)", lowerIsBetter: true, digits: 2 },
  { key: "on_time_rate", label: "On-time deliveries", lowerIsBetter: false, digits: 0 },
  { key: "capacity_violations", label: "Capacity violations", lowerIsBetter: true, digits: 0 },
  { key: "runtime_ms", label: "Compute runtime (ms)", lowerIsBetter: true, digits: 2 },
];

const CHARTS = [
  { key: "total_distance_km", label: "Distance (km)" },
  { key: "total_time_min", label: "Time (min)" },
  { key: "co2_kg", label: "Estimated CO₂ (kg)" },
] as const;

const fmtVal = (m: (typeof METRICS)[number], v: number) =>
  m.key === "on_time_rate" ? `${(v * 100).toFixed(0)}%` : v.toFixed(m.digits);

const difference = (traditional: number, optimized: number, unit: string, digits: number) => {
  const saved = traditional - optimized;
  if (Math.abs(saved) < 0.005) return `No change`;
  return `${Math.abs(saved).toFixed(digits)} ${unit} ${saved > 0 ? "less" : "more"}`;
};

interface Props {
  req: RouteRequest | null;
  res: CompareResponse | null;
  loading: boolean;
}

export default function Results({ req, res, loading }: Props) {
  if (loading) {
    return <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-slate-500">Running optimization…</div>;
  }
  if (!res || !req) {
    return (
      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
        <p className="font-medium">No routes calculated yet</p>
        <p className="mt-1 text-sm text-slate-500">Build a route in the Route Planner and click “Optimize route” to see results here.</p>
      </div>
    );
  }

  const base = res.baseline;
  const opt = res.optimized;
  const current = opt ?? base;
  const totalLoadKg = req.stops.reduce((total, stop) => total + stop.load_kg, 0);
  const feasibleRankedOptions = res.route_options.filter(
    (route) => route.feasible && route.geometry.length > 1,
  );
  const topRankedOptions = res.mode === "trained" && !res.optimized && feasibleRankedOptions.length > 1
    ? feasibleRankedOptions.slice(0, 2)
    : [];
  const rankedPair = topRankedOptions.length === 2
    ? { green: topRankedOptions[0], red: topRankedOptions[1] }
    : null;
  const optimizedIsGreener = Boolean(opt && opt.co2_kg < base.co2_kg);
  const baselineName = res.mode === "trained" ? "traditional nearest-stop route" : "demo baseline";
  const optimizedName = res.mode === "trained"
    ? optimizedIsGreener ? "PPO route with lower estimated CO₂" : "PPO route (no lower-CO₂ candidate found this run)"
    : "mock heuristic route";
  const badge =
    res.mode === "trained" ? ["Trained PPO model", "bg-green-100 text-green-800"]
    : res.mode === "demo" ? ["Demo mode: not a trained model", "bg-amber-100 text-amber-800"]
    : ["Model unavailable", "bg-slate-200 text-slate-700"];
  const rankedRoutes = topRankedOptions.map((route) => ({
    geometry: route.geometry,
    label: `Rank ${route.rank}`,
    color: route.rank === 1 ? OPT_COLOR : BASE_COLOR,
  }));
  const routes = rankedRoutes.length > 0
    ? rankedRoutes
    : [
      { geometry: base.geometry, label: baselineName, color: BASE_COLOR },
      ...(opt ? [{ geometry: opt.geometry, label: optimizedName, color: OPT_COLOR }] : []),
    ];
  const comparisonRows = rankedPair
    ? (() => {
      const redOnTime = rankedPair.red.sequence.filter((stop) => stop.on_time).length;
      const greenOnTime = rankedPair.green.sequence.filter((stop) => stop.on_time).length;
      const redRate = rankedPair.red.sequence.length
        ? redOnTime / rankedPair.red.sequence.length
        : 0;
      const greenRate = rankedPair.green.sequence.length
        ? greenOnTime / rankedPair.green.sequence.length
        : 0;
      const rateDifference = (greenRate - redRate) * 100;
      const capacityViolations = Number(totalLoadKg > req.vehicle.capacity_kg);
      return [
        {
          label: "Total distance (km)",
          red: rankedPair.red.total_distance_km.toFixed(2),
          green: rankedPair.green.total_distance_km.toFixed(2),
          improvement: difference(rankedPair.red.total_distance_km, rankedPair.green.total_distance_km, "km", 2),
        },
        {
          label: "Total route time (min)",
          red: rankedPair.red.total_time_min.toFixed(1),
          green: rankedPair.green.total_time_min.toFixed(1),
          improvement: difference(rankedPair.red.total_time_min, rankedPair.green.total_time_min, "min", 1),
        },
        {
          label: "Estimated CO₂ (kg)",
          red: rankedPair.red.co2_kg.toFixed(2),
          green: rankedPair.green.co2_kg.toFixed(2),
          improvement: difference(rankedPair.red.co2_kg, rankedPair.green.co2_kg, "kg", 2),
        },
        {
          label: "On-time deliveries",
          red: `${redOnTime}/${rankedPair.red.sequence.length} (${(redRate * 100).toFixed(0)}%)`,
          green: `${greenOnTime}/${rankedPair.green.sequence.length} (${(greenRate * 100).toFixed(0)}%)`,
          improvement: Math.abs(rateDifference) < 0.5
            ? "No change"
            : `${Math.abs(rateDifference).toFixed(0)} percentage points ${rateDifference > 0 ? "more" : "fewer"} on time`,
        },
        {
          label: "Capacity violations",
          red: String(capacityViolations),
          green: String(capacityViolations),
          improvement: "No change",
        },
      ];
    })()
    : METRICS.map((metric) => {
      const baselineValue = base[metric.key] as number;
      const optimizedValue = opt ? (opt[metric.key] as number) : null;
      const change = optimizedValue === null ? null
        : metric.lowerIsBetter ? improvement(baselineValue, optimizedValue)
        : baselineValue === 0 ? null
        : ((optimizedValue - baselineValue) / baselineValue) * 100;
      return {
        label: metric.label,
        red: fmtVal(metric, baselineValue),
        green: optimizedValue === null ? "n/a" : fmtVal(metric, optimizedValue),
        improvement: fmtPct(change),
      };
    });
  const chartRoutes = rankedPair
    ? [
      {
        name: "Rank 2 (Red)",
        total_distance_km: rankedPair.red.total_distance_km,
        total_time_min: rankedPair.red.total_time_min,
        co2_kg: rankedPair.red.co2_kg,
      },
      {
        name: "Rank 1 (Green)",
        total_distance_km: rankedPair.green.total_distance_km,
        total_time_min: rankedPair.green.total_time_min,
        co2_kg: rankedPair.green.co2_kg,
      },
    ]
    : [
      { name: "Traditional", ...base },
      ...(opt ? [{ name: "PPO", ...opt }] : []),
    ];
  const displayRoute = rankedPair ? rankedPair.green : current;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3">
        <span className={`rounded-full px-3 py-1 text-xs font-medium ${badge[1]}`}>{badge[0]}</span>
        <span className="text-sm text-slate-500">{res.model_status}</span>
        <span className="text-sm text-slate-500">
          λ={res.lambda_weight.toFixed(1)} · online PPO update #{res.agent_training_updates}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card label="Total deliveries" value={String(req.stops.length)} />
        <Card label={rankedPair ? "Distance (rank 1 route)" : `Distance (${opt ? "optimized" : "baseline"})`} value={`${displayRoute.total_distance_km.toFixed(1)} km`} />
        <Card label={rankedPair ? "Estimated time (rank 1 route)" : "Estimated time"} value={`${displayRoute.total_time_min.toFixed(0)} min`} />
        <Card label="Estimated CO₂" value={`${displayRoute.co2_kg.toFixed(2)} kg`} />
      </div>

      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Card label="CO₂ vs traditional route" value={opt ? difference(base.co2_kg, opt.co2_kg, "kg", 2) : "No qualifying alternative"} />
        <Card label="Distance vs traditional route" value={opt ? difference(base.total_distance_km, opt.total_distance_km, "km", 2) : "—"} />
        <Card label="Time vs traditional route" value={opt ? difference(base.total_time_min, opt.total_time_min, "min", 1) : "—"} />
        <Card label="On-time deliveries" value={`${Math.round(current.on_time_rate * 100)}%`} hint={`${current.sequence.filter((stop) => stop.on_time).length}/${req.stops.length} deliveries on time`} />
      </section>

      {opt && (
        <p className="text-sm text-slate-600">
          Optimization outcome: {opt.co2_kg < base.co2_kg ? `${fmtPct(improvement(base.co2_kg, opt.co2_kg))} estimated CO₂ versus the traditional route.` : "No lower-emission qualifying PPO route was found."}
          {" "}Traffic scenario: {res.traffic_multiplier.toFixed(2)}× live durations.
        </p>
      )}
      {!opt && res.optimization_failure_reasons.length > 0 && (
        <section className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <h2 className="font-semibold">No qualifying optimized route</h2>
          <ul className="mt-2 list-disc space-y-1 pl-5">
            {res.optimization_failure_reasons.map((reason) => <li key={reason}>{reason}</li>)}
          </ul>
        </section>
      )}

      <RouteMap depot={req.depot.location} stops={req.stops} routes={routes} />
      <p className="text-xs text-slate-500">
        {rankedRoutes.length > 0 ? (
          <>
            <span className="font-medium text-green-700">Green:</span> Rank 1 route
            {rankedRoutes.some((route) => route.label === "Rank 2") && (
              <> · <span className="font-medium text-red-700">Red:</span> Rank 2 route</>
            )}.{" "}
          </>
        ) : (
          <>
            <span className="font-medium text-red-700">Red:</span> {baselineName} ·{" "}
            {opt && <><span className="font-medium text-green-700">Green:</span> {optimizedName}. </>}
          </>
        )}
        Emissions use {res.emission_assumptions.kg_co2_per_km} kg CO₂/km. {res.emission_assumptions.note}
      </p>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <h2 className="mb-3 font-semibold">{rankedPair ? "Ranked route comparison" : "Baseline vs optimized"}</h2>
        {rankedPair && <p className="mb-3 text-xs text-slate-500">Comparing the red rank 2 route with the green rank 1 route.</p>}
        <div className="overflow-x-auto">
          <table className="w-full min-w-[34rem] table-fixed text-left text-sm">
            <thead className="border-b text-slate-500">
              <tr>
                <th className="py-2">Metric</th>
                <th className={rankedPair ? "text-red-700" : ""}>{rankedPair ? "Red · Rank 2" : "Baseline"}</th>
                <th className={rankedPair ? "text-green-700" : ""}>{rankedPair ? "Green · Rank 1" : "Optimized"}</th>
                <th>{rankedPair ? "Green vs red" : "Improvement"}</th>
              </tr>
            </thead>
            <tbody>
              {comparisonRows.map((row) => (
                <tr key={row.label} className="border-b last:border-0">
                  <td className="py-2">{row.label}</td>
                  <td className={rankedPair ? "text-red-700" : ""}>{row.red}</td>
                  <td className={rankedPair ? "text-green-700" : ""}>{row.green}</td>
                  <td>{row.improvement}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!opt && !rankedPair && <p className="mt-3 text-xs text-slate-500">Optimized route unavailable. Only the baseline was calculated.</p>}
      </section>

      <section className="grid gap-4 xl:grid-cols-3">
        {CHARTS.map((c) => (
          <div key={c.key} className="rounded-xl border border-slate-200 bg-white p-4">
            <h3 className="mb-2 text-sm font-medium">{c.label}</h3>
            <div className="h-48">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={[
                  ...chartRoutes.map((route) => ({
                    name: route.name,
                    value: route[c.key],
                    displayValue: route[c.key].toFixed(c.key === "total_time_min" ? 1 : 2),
                  })),
                ]} margin={{ top: 16, right: 12, bottom: 8, left: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="name"
                    height={40}
                    label={{ value: "Route option", position: "insideBottom", offset: -5 }}
                  />
                  <YAxis
                    width={64}
                    label={{
                      value: c.key === "co2_kg" ? "CO₂ (kg)" : c.label,
                      angle: -90,
                      position: "insideLeft",
                    }}
                  />
                  <Tooltip />
                  <Bar dataKey="value">
                    {[base[c.key], opt ? opt[c.key] : 0].map((_, index) => (
                      <Cell key={index} fill={index === 0 ? BASE_COLOR : OPT_COLOR} />
                    ))}
                    <LabelList dataKey="displayValue" position="top" fill="#334155" fontSize={12} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        ))}
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <h2 className="mb-3 font-semibold">Delivery sequence ({opt ? "optimized" : "baseline"})</h2>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[34rem] text-left text-sm">
            <thead className="border-b text-slate-500">
              <tr><th className="py-2">#</th><th>Stop</th><th>Arrival</th><th>Window</th><th>Status</th></tr>
            </thead>
            <tbody>
              {current.sequence.map((st, i) => {
                const stop = req.stops.find((x) => x.id === st.stop_id);
                return (
                  <tr key={st.stop_id} className="border-b last:border-0">
                    <td className="py-2">{i + 1}</td>
                    <td>{st.name}</td>
                    <td>{st.arrival_time}</td>
                    <td>{stop ? `${stop.window_start}–${stop.window_end}` : "—"}</td>
                    <td className={st.on_time ? "text-green-700" : "text-red-700"}>{st.on_time ? "On time" : "Late"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function Card({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-4">
      <p className="break-words text-xs text-slate-500">{label}</p>
      <p className="mt-1 break-words text-xl font-semibold">{value}</p>
      {hint && <p className="mt-1 text-xs text-slate-400">{hint}</p>}
    </div>
  );
}
