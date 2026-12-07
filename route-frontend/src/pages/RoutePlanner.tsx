import { useState } from "react";
import type { FormEvent } from "react";
import type { Depot, RouteRequest, Stop, VehicleType } from "../types/route";

const VEHICLES: { value: VehicleType; label: string; capacity: number }[] = [
  { value: "van", label: "Delivery van", capacity: 800 },
  { value: "small_truck", label: "Small truck", capacity: 1500 },
  { value: "ev_van", label: "Electric van", capacity: 700 },
];
const TIME = /^([01]\d|2[0-3]):[0-5]\d$/;
const inRange = (v: number, lo: number, hi: number) => Number.isFinite(v) && v >= lo && v <= hi;
const inp = "w-full min-w-0 rounded-md border border-slate-300 bg-white px-2 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-green-600";
const localTime = () => {
  const now = new Date();
  return `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
};

export function validateInputs(depot: Depot, stops: Stop[], capacity: number, departure: string): string[] {
  const errs: string[] = [];
  if (!depot.name.trim()) errs.push("Enter a depot name.");
  if (!inRange(depot.location.lat, -90, 90) || !inRange(depot.location.lng, -180, 180)) errs.push("Enter valid depot coordinates.");
  if (stops.length < 1 || stops.length > 25) errs.push("Add between 1 and 25 delivery stops.");
  if (!(capacity > 0)) errs.push("Vehicle capacity must be greater than 0 kg.");
  if (!TIME.test(departure)) errs.push("Departure time must be HH:MM.");
  stops.forEach((st, i) => {
    const tag = `Stop ${i + 1} (${st.name || "unnamed"})`;
    if (!st.name.trim()) errs.push(`${tag}: enter a stop name.`);
    if (!inRange(st.location.lat, -90, 90) || !inRange(st.location.lng, -180, 180)) errs.push(`${tag}: invalid coordinates.`);
    if (!(st.load_kg > 0)) errs.push(`${tag}: package load must be greater than 0 kg.`);
    if (!TIME.test(st.window_start) || !TIME.test(st.window_end)) errs.push(`${tag}: time windows must be HH:MM.`);
    else if (st.window_start >= st.window_end) errs.push(`${tag}: window start must be before window end.`);
  });
  return errs;
}

interface Props {
  onRun: (req: RouteRequest) => void;
  loading: boolean;
}

export default function RoutePlanner({ onRun, loading }: Props) {
  const [depot, setDepot] = useState<Depot>({
    name: "Depot",
    location: { lat: Number.NaN, lng: Number.NaN },
  });
  const [stops, setStops] = useState<Stop[]>([]);
  const [vehicle, setVehicle] = useState<VehicleType>("van");
  const [capacity, setCapacity] = useState(VEHICLES[0].capacity);
  const [departure, setDeparture] = useState(localTime);
  const [lambdaWeight, setLambdaWeight] = useState(2);
  const [errors, setErrors] = useState<string[]>([]);

  const updateStop = (i: number, patch: Partial<Stop>) =>
    setStops((prev) => prev.map((st, j) => (j === i ? { ...st, ...patch } : st)));
  const updateCoord = (i: number, key: "lat" | "lng", value: string) =>
    setStops((prev) => prev.map((st, j) => (j === i ? {
      ...st,
      location: { ...st.location, [key]: value === "" ? Number.NaN : Number(value) },
    } : st)));
  const addStop = () => {
    setStops((prev) => [...prev, {
      id: `stop-${Date.now()}`,
      name: "",
      location: { lat: Number.NaN, lng: Number.NaN },
      load_kg: 1,
      window_start: departure,
      window_end: "23:59",
    }]);
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const errs = validateInputs(depot, stops, capacity, departure);
    setErrors(errs);
    if (errs.length) return;
    onRun({
      depot,
      stops,
      vehicle: { type: vehicle, capacity_kg: capacity },
      departure_time: departure,
      lambda_weight: lambdaWeight,
    });
  };

  return (
    <form onSubmit={submit} className="space-y-6">
      <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-5">
        <h2 className="mb-1 font-semibold">Depot and vehicle</h2>
        <p className="mb-4 text-xs text-slate-500">Enter the depot and delivery stops for this route. Live TomTom traffic is used by the backend.</p>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
          <label className="text-sm">Depot name
            <input className={inp} value={depot.name} onChange={(e) => setDepot({ ...depot, name: e.target.value })} />
          </label>
          <label className="text-sm">Depot latitude
            <input className={inp} type="number" step="any" value={Number.isFinite(depot.location.lat) ? depot.location.lat : ""}
              onChange={(e) => setDepot({ ...depot, location: { ...depot.location, lat: e.target.value === "" ? Number.NaN : Number(e.target.value) } })} />
          </label>
          <label className="text-sm">Depot longitude
            <input className={inp} type="number" step="any" value={Number.isFinite(depot.location.lng) ? depot.location.lng : ""}
              onChange={(e) => setDepot({ ...depot, location: { ...depot.location, lng: e.target.value === "" ? Number.NaN : Number(e.target.value) } })} />
          </label>
          <label className="text-sm">Vehicle type
            <select className={inp} value={vehicle} onChange={(e) => {
              const v = VEHICLES.find((x) => x.value === e.target.value)!;
              setVehicle(v.value); setCapacity(v.capacity);
            }}>
              {VEHICLES.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}
            </select>
          </label>
          <label className="text-sm">Capacity (kg)
            <input className={inp} type="number" min={1} value={capacity} onChange={(e) => setCapacity(Number(e.target.value))} />
          </label>
          <label className="text-sm">Departure time
            <input className={inp} type="time" value={departure} onChange={(e) => setDeparture(e.target.value)} />
          </label>
          <label className="text-sm sm:col-span-2 xl:col-span-3">Time weight (λ): {lambdaWeight.toFixed(1)}
            <input className={inp} type="range" min={0} max={10} step={0.1} value={lambdaWeight}
              onChange={(e) => setLambdaWeight(Number(e.target.value))} />
            <span className="text-xs text-slate-500">Higher values prioritize travel time; 2.0 matches the trained checkpoint.</span>
          </label>
        </div>
      </section>

      <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-semibold">Selected delivery stops ({stops.length})</h2>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={addStop} className="rounded-md border border-slate-300 px-3 py-1.5 text-sm hover:bg-slate-50">Add stop</button>
            <button type="button" onClick={() => setStops([])} className="rounded-md border border-slate-300 px-3 py-1.5 text-sm hover:bg-slate-50">Clear</button>
          </div>
        </div>
        {stops.length === 0 && <p className="text-sm text-slate-500">No stops yet. Add and enter the locations you want routed.</p>}
        <div className="space-y-3">
          {stops.map((st, i) => (
            <div key={st.id} className="grid grid-cols-1 gap-2 rounded-lg border border-slate-100 p-3 sm:grid-cols-2 2xl:grid-cols-7">
              <label className="text-xs text-slate-600 sm:col-span-2 2xl:col-span-2">Name
                <input className={inp} value={st.name} onChange={(e) => updateStop(i, { name: e.target.value })} />
              </label>
              <label className="text-xs text-slate-600">Lat
                <input className={inp} type="number" step="any" value={Number.isFinite(st.location.lat) ? st.location.lat : ""} onChange={(e) => updateCoord(i, "lat", e.target.value)} />
              </label>
              <label className="text-xs text-slate-600">Lng
                <input className={inp} type="number" step="any" value={Number.isFinite(st.location.lng) ? st.location.lng : ""} onChange={(e) => updateCoord(i, "lng", e.target.value)} />
              </label>
              <label className="text-xs text-slate-600">Load (kg)
                <input className={inp} type="number" min={0} value={st.load_kg} onChange={(e) => updateStop(i, { load_kg: Number(e.target.value) })} />
              </label>
              <label className="min-w-0 text-xs text-slate-600">Window
                <div className="flex min-w-0 gap-1">
                  <input className={inp} type="time" value={st.window_start} onChange={(e) => updateStop(i, { window_start: e.target.value })} />
                  <input className={inp} type="time" value={st.window_end} onChange={(e) => updateStop(i, { window_end: e.target.value })} />
                </div>
              </label>
              <div className="flex items-end">
                <button type="button" onClick={() => setStops((p) => p.filter((_, j) => j !== i))}
                  className="w-full rounded-md px-2 py-1.5 text-sm text-red-700 hover:bg-red-50">Remove</button>
              </div>
            </div>
          ))}
        </div>
      </section>

      {errors.length > 0 && (
        <div className="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-700">
          <p className="mb-1 font-medium">Please fix the following:</p>
          <ul className="list-disc pl-5">{errors.map((er) => <li key={er}>{er}</li>)}</ul>
        </div>
      )}

      <button type="submit" disabled={loading}
        className="w-full rounded-md bg-green-700 px-5 py-2.5 text-sm font-medium text-white hover:bg-green-800 disabled:opacity-50 sm:w-auto">
        {loading ? "Optimizing…" : "Optimize route"}
      </button>
    </form>
  );
}
