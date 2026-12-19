# Smart Crop & GIS Land AI

A runnable minor-project demonstration for precision agronomy using Flask, a pure-Python CART Random Forest, SQLite, Leaflet and Pillow.

## Features
- Crop prediction from N, P, K, pH, temperature, humidity and seasonal rainfall.
- 25-tree CART Random Forest implemented in `model.py` without scikit-learn.
- Leaflet map with click-to-mark and browser GPS.
- Flood/soil safety guardrail demonstration.
- Bigha/Katha/Acre input calculator.
- RGB colour-ratio leaf image screening (not disease diagnosis).
- Batch test lab (1–100 synthetic scenarios).
- SQLite farm history with delete.

## Run locally (Windows)
1. Install Python 3.10 or newer.
2. Extract the ZIP and open this folder in VS Code.
3. Open Terminal in this folder and run:

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

4. Open http://127.0.0.1:5000 in your browser.

If `py` is not recognized, use `python` instead.

## Deploy on Render
1. Create a GitHub repository and upload all files in this folder.
2. In Render, choose **New + → Web Service** and connect that repository.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`
5. Deploy. The generated Render URL is your live project link.

For a real production system, configure `SECRET_KEY`, persistent storage for SQLite/uploads, and replace demonstration data with verified field data.

## Important academic transparency
The report describes 2,245 records and 25 crop classes. This runnable package generates 2,245 **synthetic demonstration rows** at startup to make the model train and run without an external dataset download. They are not the report's original measured records. The tree-agreement score is not a calibrated probability. Replace the synthetic generator with the authentic, cited dataset before claiming experimental accuracy.

The fertilizer values are illustrative report-based calculations and must not be treated as farm prescriptions. The leaf module performs basic RGB colour screening, not medical-grade or laboratory plant disease diagnosis.
