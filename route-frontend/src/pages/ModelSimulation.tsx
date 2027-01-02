import { useEffect, useMemo, useState } from "react";
import type { CompareResponse, ModelMetrics, RouteRequest } from "../types/route";
import { errorMessage, getRouteService } from "../services/routeService";
import { Bar, BarChart, CartesianGrid, LabelList, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

const service = getRouteService();
const chartCard = "rounded-xl border border-slate-200 bg-white p-5";

interface Props {
  req: RouteRequest | null;
  res: CompareResponse | null;
  loading: boolean;
  onSimulate: (req: RouteRequest) => void;
}

export default function ModelSimulation({ req, res, loading, onSimulate }: Props) {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [metricsError, setMetricsError] = useState<string | null>(null);
  const [trafficMultiplier, setTrafficMultiplier] = useState(req?.traffic_multiplier ?? 1);
  const [simulationNotice, setSimulationNotice] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    service.modelMetrics()
      .then((data) => { if (active) setMetrics(data); })
      .catch((error: unknown) => { if (active) setMetricsError(errorMessage(error)); })
      .finally(() => { if (active) setMetricsLoading(false); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    setTrafficMultiplier(req?.traffic_multiplier ?? 1);
  }, [req]);

  const selectedHistory = useMemo(() => {
    const history = metrics?.training_history["2.0"] ?? [];
    return history.map((point) => ({
      ...point,
      stepsLabel: `${Math.round(point.steps / 1000)}k`,
    }));
  }, [metrics]);

  const meanReward = selectedHistory.length
    ? selectedHistory.reduce((total, point) => total + point.reward, 0) / selectedHistory.length
    : null;
  const latest = selectedHistory[selectedHistory.length - 1];
  const hasMetrics = Boolean(metrics && Object.keys(metrics.training_history).length);

  const simulate = () => {
    if (!req) return;
    const now = new Date();
    const currentTime = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
    const requestedMinutes = req.departure_time.split(":").map(Number);
    const currentMinutes = now.getHours() * 60 + now.getMinutes();
    const departureMinutes = requestedMinutes[0] * 60 + requestedMinutes[1];
    const departureTime = currentMinutes - departureMinutes > 1
      ? currentTime
      : req.departure_time;
    setSimulationNotice(
      departureTime === req.departure_time
        ? null
        : `Departure time advanced to ${departureTime}; live traffic routing only supports now or later today.`,
    );
    onSimulate({ ...req, departure_time: departureTime, traffic_multiplier: trafficMultiplier });
  };

  return (
    <div className="space-y-6">
      <section className={chartCard}>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="font-semibold">PPO model status</h2>
            <p className="mt-1 text-sm text-slate-500">
              {metricsLoading ? "Loading model telemetry…" : metrics?.model_loaded ? "Trained model loaded" : "Model is not loaded"}
              {metrics?.model_checkpoint && <> · checkpoint: <span className="break-all">{metrics.model_checkpoint}</span></>}
            </p>
          </div>
          <div className="rounded-full bg-green-50 px-3 py-1 text-sm font-medium text-green-800">
            Online updates: {metrics?.training_updates ?? "—"}
          </div>
        </div>
        {metricsError && <p role="alert" className="mt-4 rounded-md bg-red-50 p-3 text-sm text-red-700">{metricsError}</p>}
        {!metricsLoading && !metricsError && !hasMetrics && (
          <p className="mt-4 text-sm text-amber-700">Recorded PPO training history is unavailable in this data source.</p>
        )}
        {hasMetrics && (
          <div className="mt-5 grid gap-3 sm:grid-cols-3">
            <Metric label="Mean recorded reward (λ=2.0)" value={meanReward?.toFixed(2) ?? "—"} />
            <Metric label="Latest recorded CO₂ / episode" value={latest ? `${latest.co2.toFixed(2)} kg` : "—"} />
            <Metric label="Latest recorded episode time" value={latest ? `${latest.time.toFixed(1)} min` : "—"} />
          </div>
        )}
      </section>

      {hasMetrics && (
        <section className={chartCard}>
          <h2 className="mb-3 font-semibold">Training progress (λ=2.0)</h2>
          <p className="mb-3 text-xs text-slate-500">Recorded checkpoint values from the supplied training history; higher reward is better.</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={selectedHistory} margin={{ top: 8, right: 12, bottom: 8, left: 8 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis
                  dataKey="stepsLabel"
                  height={40}
                  label={{ value: "Training steps (thousands)", position: "insideBottom", offset: -5 }}
                />
                <YAxis
                  width={64}
                  label={{ value: "Average reward", angle: -90, position: "insideLeft" }}
                />
                <Tooltip />
                <Line type="monotone" dataKey="reward" name="Average reward" stroke="#15803d" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-5 grid gap-4 lg:grid-cols-2">
            <TrainingMetricChart title="CO₂ per episode (kg)" dataKey="co2" data={selectedHistory} color="#0f766e" />
            <TrainingMetricChart title="Episode travel time (min)" dataKey="time" data={selectedHistory} color="#2563eb" />
          </div>
        </section>
      )}

      <section className={chartCard}>
        <h2 className="font-semibold">Hourly traffic profile</h2>
        <p className="mt-1 text-xs text-slate-500">Traffic multipliers from the project dataset (1.0 = unscaled travel time).</p>
        {metrics?.traffic_profile.length ? (
          <div className="mt-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metrics.traffic_profile} margin={{ top: 16, right: 12, bottom: 8, left: 8 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="hour"
                  tickFormatter={(hour: number) => `${String(hour).padStart(2, "0")}:00`}
                  height={40}
                  label={{ value: "Hour of day", position: "insideBottom", offset: -5 }}
                />
                <YAxis
                  width={64}
                  label={{ value: "Traffic multiplier (×)", angle: -90, position: "insideLeft" }}
                />
                <Tooltip labelFormatter={(hour) => `${String(hour).padStart(2, "0")}:00`} />
                <Bar dataKey="multiplier" name="Traffic multiplier" fill="#64748b">
                  <LabelList dataKey="multiplier" position="top" fill="#334155" fontSize={11} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : !metricsLoading && <p className="mt-3 text-sm text-slate-500">Traffic profile is unavailable.</p>}
      </section>

      <section className={`${chartCard} space-y-4`}>
        <div>
          <h2 className="font-semibold">Traffic scenario simulation</h2>
          <p className="mt-1 text-sm text-slate-500">
            Scale the live traffic-aware travel durations and rerun the route comparison. Distance and base emissions remain tied to the calculated road geometry.
          </p>
        </div>
        <label className="block max-w-xl text-sm">
          Scenario duration factor: <strong>{trafficMultiplier.toFixed(2)}×</strong>
          <input
            className="mt-2 w-full accent-green-700"
            type="range"
            min="0.5"
            max="2.5"
            step="0.05"
            value={trafficMultiplier}
            onChange={(event) => setTrafficMultiplier(Number(event.target.value))}
            aria-label="Traffic scenario duration factor"
          />
          <span className="flex justify-between text-xs text-slate-500"><span>0.5× faster</span><span>1.0× live</span><span>2.5× slower</span></span>
        </label>
        {res && (
          <p className="text-sm text-slate-600">
            Last comparison used {res.traffic_multiplier.toFixed(2)}× traffic. Current selected route time: {res.optimized?.total_time_min.toFixed(1) ?? res.baseline.total_time_min.toFixed(1)} min.
          </p>
        )}
        {simulationNotice && <p role="status" className="text-sm text-amber-700">{simulationNotice}</p>}
        {!req && <p className="text-sm text-amber-700">Create a route in Route Planner before running a traffic scenario.</p>}
        <button
          type="button"
          onClick={simulate}
          disabled={!req || loading}
          className="rounded-md bg-green-700 px-4 py-2 text-sm font-medium text-white hover:bg-green-800 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? "Simulating…" : "Run traffic scenario"}
        </button>
      </section>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="rounded-lg bg-slate-50 p-3"><p className="text-xs text-slate-500">{label}</p><p className="mt-1 text-lg font-semibold">{value}</p></div>;
}

function TrainingMetricChart({
  title,
  dataKey,
  data,
  color,
}: {
  title: string;
  dataKey: "co2" | "time";
  data: { stepsLabel: string; co2: number; time: number }[];
  color: string;
}) {
  return (
    <div>
      <h3 className="mb-2 text-sm font-medium">{title}</h3>
      <div className="h-52">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, bottom: 8, left: 8 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis
              dataKey="stepsLabel"
              height={40}
              label={{ value: "Training steps (thousands)", position: "insideBottom", offset: -5 }}
            />
            <YAxis
              width={64}
              label={{
                value: dataKey === "co2" ? "CO₂ emissions (kg/episode)" : "Travel time (min/episode)",
                angle: -90,
                position: "insideLeft",
              }}
            />
            <Tooltip />
            <Line type="monotone" dataKey={dataKey} name={title} stroke={color} strokeWidth={2} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
