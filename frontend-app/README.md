# TremorLens ML — Frontend

The TremorLens ML frontend is a React application built with Vite. It provides the dashboard interface and communicates with the FastAPI backend.

## Requirements

- Node.js and npm
- The TremorLens ML backend running locally

## Installation

From the `frontend-app` directory:

```powershell
npm install
```

## Development

```powershell
npm run dev
```

Open the local URL printed by Vite, normally `http://localhost:5173`.

## Backend configuration

The default API base URL is `http://127.0.0.1:8000/api/v1`. To use a different backend URL, create a `frontend-app/.env` file containing:

```env
VITE_API_URL=http://127.0.0.1:8000/api/v1
```

Do not put database credentials, API keys, or other secrets in frontend environment variables.

## Quality checks

```powershell
npm run lint
npm run build
```

The production build is generated in `dist/`.
