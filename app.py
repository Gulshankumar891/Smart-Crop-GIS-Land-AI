from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from werkzeug.utils import secure_filename
from pathlib import Path
from datetime import datetime
import sqlite3, os, uuid
from model import train_forest, predict_crop, FEATURE_NAMES, make_demo_dataset
from PIL import Image
from io import BytesIO

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "smartcrop.db"
UPLOAD_DIR = BASE / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-before-production")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
ALLOWED = {"png", "jpg", "jpeg", "webp"}

# Small pure-Python model is trained at startup from reproducible demonstration data.
MODEL = train_forest(make_demo_dataset())

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS plots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL, farmer TEXT, village TEXT, crop TEXT,
            n REAL, p REAL, k REAL, ph REAL, temp REAL, humidity REAL, rainfall REAL,
            flood TEXT, soil TEXT, latitude TEXT, longitude TEXT
        )""")
init_db()

def form_values(source):
    return {k: float(source.get(k, default)) for k, default in {
        "n":"90", "p":"42", "k":"43", "ph":"6.5",
        "temp":"24.5", "humidity":"70", "rainfall":"100"
    }.items()}

def advice_for(crop, flood):
    notes = {
        "Wheat":"Rabi crop. Use locally recommended seed and split nutrient application; check soil test first.",
        "Mustard":"Rabi oilseed. Prefer a well-drained seedbed and follow local sowing guidance.",
        "Sugarcane":"Long-duration crop. Plan irrigation and nutrient application with local extension advice.",
        "Maize":"Ensure drainage in waterlogged fields and use a locally suitable variety.",
        "Rice":"Maintain suitable water management and use locally recommended varieties."
    }
    advice = notes.get(crop, "Confirm variety, sowing window and input dose with your local agriculture extension officer.")
    if "Diara" in flood or "Recession" in flood:
        advice += " Floodplain note: reassess field drainage and recession stage before sowing."
    return advice

@app.route("/")
def home():
    return render_template("index.html", crops=sorted(MODEL["classes"]))

@app.route("/recommend", methods=["POST"])
def recommend():
    try:
        vals = form_values(request.form)
        flood = request.form.get("flood", "Non-Flooded Irrigated")
        soil = request.form.get("soil", "Purani Domat (Old Alluvial)")
        crop, confidence, votes = predict_crop(MODEL, vals)
        # Deterministic safety layer: avoid permanent orchard recommendations in flood-prone new silt.
        safety_note = ""
        if ("Diara" in flood or "Recession" in flood) and soil.startswith("Gaad") and crop in {"Papaya", "Coconut", "Apple", "Orange"}:
            crop = "Maize"
            safety_note = "Land-safety rule changed a flood-sensitive orchard suggestion to Maize for this demo scenario."
        return render_template("result.html", crop=crop, confidence=confidence,
                               votes=votes, vals=vals, flood=flood, soil=soil,
                               advice=advice_for(crop, flood), safety_note=safety_note)
    except Exception as e:
        flash(f"Please check your input values: {e}", "error")
        return redirect(url_for("home"))

@app.route("/save", methods=["POST"])
def save():
    vals = form_values(request.form)
    crop = request.form.get("crop", "Not specified")
    with db() as con:
        con.execute("""INSERT INTO plots
        (created_at,farmer,village,crop,n,p,k,ph,temp,humidity,rainfall,flood,soil,latitude,longitude)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), request.form.get("farmer",""),
         request.form.get("village",""), crop, vals["n"], vals["p"], vals["k"],
         vals["ph"], vals["temp"], vals["humidity"], vals["rainfall"],
         request.form.get("flood",""), request.form.get("soil",""),
         request.form.get("latitude",""), request.form.get("longitude","")))
    flash("Farm record saved.", "success")
    return redirect(url_for("history"))

@app.route("/history")
def history():
    with db() as con:
        rows = con.execute("SELECT * FROM plots ORDER BY id DESC").fetchall()
    return render_template("history.html", rows=rows)

@app.route("/delete/<int:record_id>", methods=["POST"])
def delete_record(record_id):
    with db() as con:
        con.execute("DELETE FROM plots WHERE id=?", (record_id,))
    flash("Record deleted.", "success")
    return redirect(url_for("history"))

@app.route("/calculator", methods=["GET","POST"])
def calculator():
    result = None
    if request.method == "POST":
        area = max(0, float(request.form.get("area", 1)))
        unit = request.form.get("unit", "Bigha")
        acres = area * {"Bigha":0.62, "Katha":0.031, "Acre":1.0}[unit]
        # Illustrative values based on report's example table; not a prescription.
        result = {"acres": round(acres, 3), "urea": round(110*acres,1),
                  "dap": round(55*acres,1), "mop": round(35*acres,1),
                  "seed": round(45*acres,1)}
    return render_template("calculator.html", result=result)

@app.route("/doctor", methods=["GET","POST"])
def doctor():
    scan = None
    if request.method == "POST":
        f = request.files.get("leaf")
        if not f or not f.filename or f.filename.rsplit(".",1)[-1].lower() not in ALLOWED:
            flash("Upload a PNG, JPG or WEBP image.", "error")
        else:
            try:
                im = Image.open(f.stream).convert("RGB").resize((160,160))
                pixels = list(im.getdata())
                green = sum(1 for r,g,b in pixels if g > r*1.12 and g > b*0.92)
                yellow = sum(1 for r,g,b in pixels if r > 100 and g > 90 and b < g*0.85)
                brown = sum(1 for r,g,b in pixels if r > 55 and g > 35 and r > g*1.15 and g > b*1.1)
                total = len(pixels)
                scan = {"green":round(green/total*100,1),"yellow":round(yellow/total*100,1),
                        "brown":round(brown/total*100,1),
                        "message":"RGB colour screening only. This is not a disease diagnosis; verify with an agronomist."}
            except Exception:
                flash("Could not read that image. Please try another image.", "error")
    return render_template("doctor.html", scan=scan)

@app.route("/batch", methods=["GET","POST"])
def batch():
    results = []
    if request.method == "POST":
        count = min(100, max(1, int(request.form.get("count", 10))))
        rng = __import__("random").Random(42)
        for i in range(count):
            vals = {"n":rng.uniform(20,140),"p":rng.uniform(10,100),"k":rng.uniform(10,120),
                    "ph":rng.uniform(5,8),"temp":rng.uniform(12,38),
                    "humidity":rng.uniform(35,95),"rainfall":rng.uniform(30,250)}
            crop, conf, _ = predict_crop(MODEL, vals)
            results.append((i+1,crop,round(conf*100,1)))
    return render_template("batch.html", results=results)

@app.route("/guide")
def guide():
    return render_template("guide.html")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    vals = {k:float(data[k]) for k in FEATURE_NAMES}
    crop, confidence, votes = predict_crop(MODEL, vals)
    return jsonify({"crop":crop,"confidence":round(confidence,3),"votes":votes,
                    "note":"Demonstration model; validate with local agronomic data."})

@app.errorhandler(413)
def too_large(_):
    flash("Image is larger than 5 MB.", "error")
    return redirect(url_for("doctor"))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
