Trade Route Optimization System for minimizing CO2 emissions.

## Run the application

```powershell
npm install
npm --prefix route-frontend install
npm run dev
```

`npm run dev` starts the FastAPI backend and Vite frontend together. Open
`http://localhost:5173`; the API is available at `http://localhost:8000`.
Press Ctrl+C once to stop both processes.

Before the first run, prepare the backend environment and API key:

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if (-not (Test-Path backend\.env)) { Copy-Item backend\.env.example backend\.env }
```

Set `TOMTOM_API_KEY` in `backend\.env`. Keep API keys out of frontend
configuration.

## Backend

See [backend/README.md](backend/README.md) for setup, API endpoints, tests, and
how to configure the supplied λ=2.0 PPO checkpoint and TomTom API key for
live-traffic routing.
