// Shared contract between frontend and FastAPI backend.
// The backend's Pydantic schemas must produce exactly these shapes.

export type VehicleType = "van" | "small_truck" | "ev_van";
export type ResultMode = "demo" | "trained" | "unavailable";

export interface LatLng {
  lat: number;
  lng: number;
}

export interface Depot {
  name: string;
  location: LatLng;
}

export interface Stop {
  id: string;
  name: string;
  location: LatLng;
  load_kg: number;
  window_start: string; // "HH:MM"
  window_end: string;   // "HH:MM"
  synthetic?: boolean;  // true for generated Bengaluru demo records
}

export interface VehicleSpec {
  type: VehicleType;
  capacity_kg: number;
}

export interface RouteRequest {
  depot: Depot;
  stops: Stop[];
  vehicle: VehicleSpec;
  departure_time: string; // "HH:MM"
  lambda_weight: number;
  traffic_multiplier: number; // scenario scale applied to live traffic-aware durations
}

export interface StopArrival {
  stop_id: string;
  name: string;
  arrival_time: string; // "HH:MM"
  on_time: boolean;
}

export interface RouteResult {
  label: string;
  sequence: StopArrival[];
  geometry: [number, number][]; // [lat, lng] polyline points
  total_distance_km: number;
  total_time_min: number;
  co2_kg: number;               // estimated, not measured
  fuel_l?: number;
  on_time_rate: number;         // 0..1
  capacity_violations: number;
  runtime_ms: number;
}

export interface RouteOption {
  rank: number;
  sequence: StopArrival[];
  geometry: [number, number][];
  total_distance_km: number;
  total_time_min: number;
  co2_kg: number;
  objective_score: number;
  feasible: boolean;
  improves_co2: boolean;
  is_best_balanced: boolean;
  is_lowest_co2: boolean;
  failure_reasons: string[];
}

export interface CompareResponse {
  mode: ResultMode;
  model_status: string;
  baseline: RouteResult;
  optimized: RouteResult | null; // null when no trained model is available
  route_options: RouteOption[];
  route_options_complete: boolean;
  optimization_failure_reasons: string[];
  lambda_weight: number;
  traffic_multiplier: number;
  agent_training_updates: number;
  emission_assumptions: { kg_co2_per_km: number; note: string };
}

export interface TrainingPoint {
  steps: number;
  co2: number;
  time: number;
  reward: number;
}

export interface TrafficProfilePoint {
  hour: number;
  multiplier: number;
}

export interface ModelMetrics {
  model_loaded: boolean;
  model_checkpoint: string | null;
  training_updates: number;
  training_history: Record<string, TrainingPoint[]>;
  traffic_profile: TrafficProfilePoint[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_checkpoint: string | null;
  live_routing_available: boolean;
}

export interface RouteService {
  health(): Promise<HealthResponse>;
  compare(req: RouteRequest): Promise<CompareResponse>;
  modelMetrics(): Promise<ModelMetrics>;
}
