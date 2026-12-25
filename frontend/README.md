# Frontend

The TremorLens ML frontend is a standalone HTML, CSS and JavaScript application.

Main file: `index.html`

## Run locally

From the project root:

```powershell
python -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500`.

The frontend collects latitude, longitude, magnitude and magnitude type. It sends these values to the FastAPI backend at `http://127.0.0.1:8000/predict` and displays the returned estimate.

The FastAPI backend must be running separately.

The displayed value is an estimate of catalogue-reported depth, not verified physical depth.
