import re
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

CURRENT_YEAR = 2026

# -----------------------------------------------------------------------------
# 1. REAL INDIAN CAR MODEL DATABASE  (ex-showroom price ₹ Lakh, engine cc, fuels)
# -----------------------------------------------------------------------------
MODEL_DATABASE = {
    "Maruti Suzuki": {
        "Alto K10":        (4.09,  998,  ["Petrol", "CNG"]),
        "S-Presso":        (4.26,  998,  ["Petrol", "CNG"]),
        "Wagon R":         (5.54,  1197, ["Petrol", "CNG"]),
        "Celerio":         (5.64,  998,  ["Petrol", "CNG"]),
        "Swift":           (6.49,  1197, ["Petrol", "CNG"]),
        "Baleno":          (6.66,  1197, ["Petrol", "CNG"]),
        "Fronx":           (7.46,  1197, ["Petrol", "CNG"]),
        "Dzire":           (6.79,  1197, ["Petrol", "CNG"]),
        "Brezza":          (8.34,  1462, ["Petrol", "CNG"]),
        "Ertiga":          (8.69,  1462, ["Petrol", "CNG"]),
        "Ciaz":            (9.30,  1462, ["Petrol"]),
        "Grand Vitara":    (11.02, 1462, ["Petrol", "Hybrid"]),
    },
    "Hyundai": {
        "Grand i10 Nios":  (5.92,  1197, ["Petrol", "CNG"]),
        "Exter":           (6.00,  1197, ["Petrol", "CNG"]),
        "i20":             (7.04,  1197, ["Petrol"]),
        "Aura":            (6.48,  1197, ["Petrol", "CNG"]),
        "Venue":           (7.89,  1197, ["Petrol", "Diesel"]),
        "Verna":           (9.42,  1482, ["Petrol"]),
        "Creta":           (10.87, 1497, ["Petrol", "Diesel"]),
        "Alcazar":         (17.00, 1499, ["Petrol", "Diesel"]),
        "Tucson":          (30.05, 1999, ["Petrol", "Diesel"]),
    },
    "Tata": {
        "Tiago":           (5.64,  1199, ["Petrol", "CNG", "EV"]),
        "Tigor":           (7.19,  1199, ["Petrol", "CNG", "EV"]),
        "Altroz":          (6.99,  1199, ["Petrol", "Diesel", "CNG"]),
        "Punch":           (6.12,  1199, ["Petrol", "CNG", "EV"]),
        "Nexon":           (7.99,  1199, ["Petrol", "Diesel", "EV"]),
        "Harrier":         (14.99, 1956, ["Petrol", "Diesel"]),
        "Safari":          (15.99, 1956, ["Petrol", "Diesel"]),
    },
    "Mahindra": {
        "Bolero":          (9.89,  1498, ["Diesel"]),
        "XUV 3XO":         (7.99,  1197, ["Petrol", "Diesel"]),
        "Thar":            (11.34, 1497, ["Petrol", "Diesel"]),
        "Scorpio-N":       (13.59, 1997, ["Petrol", "Diesel"]),
        "XUV700":          (13.99, 1999, ["Petrol", "Diesel"]),
        "XUV400 EV":       (15.49, 0,    ["EV"]),
    },
    "Toyota": {
        "Glanza":          (6.98,  1197, ["Petrol", "CNG"]),
        "Taisor":          (7.73,  1197, ["Petrol", "CNG"]),
        "Urban Cruiser Hyryder": (11.14, 1462, ["Petrol", "Hybrid"]),
        "Innova Crysta":   (19.99, 2393, ["Petrol", "Diesel"]),
        "Innova HyCross":  (25.21, 1987, ["Petrol", "Hybrid"]),
        "Fortuner":        (33.43, 2694, ["Petrol", "Diesel"]),
        "Hilux":           (30.40, 2393, ["Diesel"]),
        "Camry":           (48.00, 2487, ["Hybrid"]),
    },
    "Honda": {
        "Amaze":           (7.57,  1199, ["Petrol"]),
        "City":            (11.82, 1498, ["Petrol"]),
        "Elevate":         (11.73, 1498, ["Petrol"]),
    },
    "Kia": {
        "Syros":           (9.00,  1197, ["Petrol", "Diesel"]),
        "Sonet":           (7.99,  1197, ["Petrol", "Diesel"]),
        "Seltos":          (10.89, 1497, ["Petrol", "Diesel"]),
        "Carens":          (10.45, 1497, ["Petrol", "Diesel"]),
        "Carnival":        (32.00, 2151, ["Diesel"]),
        "EV6":             (65.00, 0,    ["EV"]),
    },
    "Volkswagen": {
        "Virtus":          (11.56, 999,  ["Petrol"]),
        "Taigun":          (11.70, 999,  ["Petrol"]),
        "Tiguan":          (35.17, 1984, ["Petrol"]),
    },
    "Skoda": {
        "Slavia":          (11.53, 999,  ["Petrol"]),
        "Kushaq":          (11.89, 999,  ["Petrol"]),
        "Kodiaq":          (39.99, 1984, ["Petrol"]),
    },
    "MG": {
        "Astor":           (9.98,  1349, ["Petrol"]),
        "Hector":          (13.99, 1451, ["Petrol", "Diesel"]),
        "ZS EV":           (18.98, 0,    ["EV"]),
        "Windsor EV":      (13.99, 0,    ["EV"]),
        "Gloster":         (37.50, 1996, ["Diesel"]),
    },
    "Jeep": {
        "Compass":         (20.69, 1368, ["Petrol", "Diesel"]),
        "Meridian":        (33.00, 1956, ["Diesel"]),
    },
    "BMW": {
        "3 Series":        (61.90, 1998, ["Petrol", "Diesel"]),
        "5 Series":        (74.90, 1998, ["Petrol", "Diesel"]),
        "X1":              (49.00, 1499, ["Petrol", "Diesel"]),
        "X3":              (68.50, 1998, ["Petrol", "Diesel"]),
    },
    "Audi": {
        "A4":              (46.99, 1984, ["Petrol"]),
        "Q3":              (43.99, 1984, ["Petrol"]),
    },
    "Mercedes-Benz": {
        "C-Class":         (59.00, 1496, ["Petrol"]),
        "E-Class":         (78.50, 1993, ["Petrol"]),
        "GLC":             (74.50, 1993, ["Petrol", "Diesel"]),
    },
}

# Resale-strength by brand (lower = holds value better, Indian used-car market)
BRAND_RETENTION = {
    "Maruti Suzuki": 0.90, "Toyota": 0.80, "Honda": 0.88,
    "Mahindra": 0.95, "Hyundai": 0.95, "Kia": 0.95,
    "Tata": 1.00, "Volkswagen": 1.02, "Skoda": 1.02,
    "MG": 1.05, "Jeep": 1.05, "BMW": 1.10, "Audi": 1.10,
    "Mercedes-Benz": 1.08,
}

# -----------------------------------------------------------------------------
# 2. REALISTIC MARKET VALUATION ENGINE  (age curve + km + owners + fuel)
# -----------------------------------------------------------------------------
def depreciation_factor(age, brand):
    """Compound on-road depreciation for 'age' years, adjusted for brand resale strength."""
    rf = BRAND_RETENTION.get(brand, 1.0)
    dep = 1.0
    for y in range(1, age + 1):
        if y == 1:    rate = 0.13
        elif y == 2:  rate = 0.11
        elif y <= 5:  rate = 0.085
        elif y <= 10: rate = 0.06
        else:         rate = 0.045
        dep *= (1 - rate * rf)
    return dep


def compute_market_value(ex_showroom, age, kms, owners, fuel, engine_cc, brand):
    """Estimated current used-car market value in ₹ Lakh (Indian market logic)."""
    dep = depreciation_factor(age, brand)
    expected_km = 14000 if fuel == "Diesel" else 11000
    km_penalty = max(0.0, kms - age * expected_km) * 0.00003   # ~₹0.3L per 10k km over-use
    owner_pen = {1: 0.0, 2: 0.04, 3: 0.09, 4: 0.14}[owners]
    fuel_adj = {"Petrol": 1.0,
                "Diesel": 1.02 if engine_cc >= 1500 else 1.0,
                "CNG": 0.96, "EV": 0.94, "Hybrid": 1.06}[fuel]
    value = ex_showroom * dep * (1 - owner_pen) * fuel_adj - km_penalty
    return max(0.35, value)


# -----------------------------------------------------------------------------
# 3. TRAINING DATA GENERATION (built on the real model database)
# -----------------------------------------------------------------------------
def generate_training_data(n_samples=8000, seed=42):
    rng = np.random.default_rng(seed)
    brands = list(MODEL_DATABASE.keys())
    rows = []
    for _ in range(n_samples):
        brand = brands[rng.integers(len(brands))]
        model_name = list(MODEL_DATABASE[brand].keys())[rng.integers(len(MODEL_DATABASE[brand]))]
        ex_showroom, engine_cc, fuels = MODEL_DATABASE[brand][model_name]
        fuel = fuels[rng.integers(len(fuels))]
        year = int(rng.integers(2010, CURRENT_YEAR + 1))
        age = CURRENT_YEAR - year
        if year == CURRENT_YEAR:
            kms = int(rng.integers(500, 9000))
            owners = 1
        else:
            kms = int(rng.integers(6, 22) * 1000 * age)
            if age <= 2:       owners = 1
            elif age <= 5:     owners = int(rng.choice([1, 2], p=[0.75, 0.25]))
            elif age <= 8:     owners = int(rng.choice([1, 2, 3], p=[0.50, 0.40, 0.10]))
            else:              owners = int(rng.choice([1, 2, 3, 4], p=[0.35, 0.40, 0.20, 0.05]))
        value = compute_market_value(ex_showroom, max(age, 1), kms, owners, fuel, engine_cc, brand)
        value *= (1 + rng.normal(0, 0.02))
        rows.append([age, kms, engine_cc, ex_showroom, owners, fuel, max(0.35, value)])
    df = pd.DataFrame(rows, columns=["age", "kms", "engine_cc", "ex_showroom", "owners", "fuel", "price"])
    fuel_dummies = pd.get_dummies(df["fuel"], prefix="fuel").astype(float)
    X = pd.concat([df[["age", "kms", "engine_cc", "ex_showroom", "owners"]], fuel_dummies], axis=1)
    return df, X, df["price"].astype(float)


# -----------------------------------------------------------------------------
# 4. MODEL TRAINING
# -----------------------------------------------------------------------------
@st.cache_resource
def train_valuation_engine():
    df, X, y = generate_training_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    model = RandomForestRegressor(n_estimators=250, max_depth=16, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    test_r2 = r2_score(y_test, model.predict(X_test))
    return model, list(X.columns), test_r2


def predict_price(model, feature_cols, age, kms, engine_cc, ex_showroom, owners, fuel):
    row = pd.DataFrame([[age, kms, engine_cc, ex_showroom, owners]],
                       columns=["age", "kms", "engine_cc", "ex_showroom", "owners"])
    for c in feature_cols:
        if c.startswith("fuel_"):
            row[c] = 0.0
    row[f"fuel_{fuel}"] = 1.0
    return float(model.predict(row[feature_cols])[0])


# -----------------------------------------------------------------------------
# 4b. LIVE CAR IMAGE  (Wikipedia + Wikimedia Commons - free, no API key)
#     Pipeline:  manual override -> exact Wikipedia titles -> Wikipedia search
#                -> Commons photo search (newest first) -> placeholder
# -----------------------------------------------------------------------------
WIKI_API = "https://en.wikipedia.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "AutoValuateAI/3.4 (educational project; python-requests)"}

CAR_WORDS = re.compile(
    r"\b(car|cars|suv|hatchback|sedan|saloon|crossover|mpv|minivan|pickup|pick-up|"
    r"vehicle|automobile|coupe|coupé|sport utility|subcompact|compact|off-road)\b", re.I)

# Paste direct image URLs here to force a specific photo for any car, e.g.
# ("Tata", "Punch"): "https://upload.wikimedia.org/....jpg"
CAR_IMAGE_OVERRIDES = {}

# Exact Wikipedia article titles for models whose names are not obvious.
TITLE_HINTS = {
    ("Maruti Suzuki", "Alto K10"):      ["Suzuki Alto", "Maruti Suzuki Alto"],
    ("Maruti Suzuki", "S-Presso"):      ["Suzuki S-Presso", "Maruti Suzuki S-Presso"],
    ("Maruti Suzuki", "Wagon R"):       ["Suzuki Wagon R", "Maruti Suzuki Wagon R"],
    ("Maruti Suzuki", "Celerio"):       ["Suzuki Celerio", "Maruti Suzuki Celerio"],
    ("Maruti Suzuki", "Swift"):         ["Suzuki Swift", "Maruti Suzuki Swift"],
    ("Maruti Suzuki", "Baleno"):        ["Suzuki Baleno (2015)", "Suzuki Baleno (2022)", "Maruti Suzuki Baleno"],
    ("Maruti Suzuki", "Fronx"):         ["Suzuki Fronx", "Maruti Suzuki Fronx"],
    ("Maruti Suzuki", "Dzire"):         ["Suzuki Dzire", "Maruti Suzuki Dzire", "Suzuki Swift Dzire"],
    ("Maruti Suzuki", "Brezza"):        ["Suzuki Brezza", "Maruti Suzuki Brezza", "Suzuki Vitara Brezza"],
    ("Maruti Suzuki", "Ertiga"):        ["Suzuki Ertiga", "Maruti Suzuki Ertiga"],
    ("Maruti Suzuki", "Ciaz"):          ["Suzuki Ciaz", "Maruti Suzuki Ciaz"],
    ("Maruti Suzuki", "Grand Vitara"):  ["Suzuki Grand Vitara (2022)", "Maruti Suzuki Grand Vitara", "Suzuki Grand Vitara"],
    ("Hyundai", "Grand i10 Nios"):      ["Hyundai Grand i10 Nios", "Hyundai Grand i10"],
    ("Hyundai", "i20"):                 ["Hyundai i20 (2020)", "Hyundai i20", "Hyundai i20 (BC3)"],
    ("Hyundai", "Verna"):               ["Hyundai Verna", "Hyundai Accent"],
    ("Hyundai", "Alcazar"):             ["Hyundai Alcazar"],
    ("Tata", "Punch"):                  ["Tata Punch", "Tata Punch (car)"],
    ("Tata", "Altroz"):                 ["Tata Altroz"],
    ("Mahindra", "XUV 3XO"):            ["Mahindra XUV 3XO", "Mahindra XUV300"],
    ("Mahindra", "Scorpio-N"):          ["Mahindra Scorpio N", "Mahindra Scorpio"],
    ("Mahindra", "XUV400 EV"):          ["Mahindra XUV400", "Mahindra XUV400 EV"],
    ("Toyota", "Urban Cruiser Hyryder"): ["Toyota Urban Cruiser Hyryder", "Toyota Hyryder"],
    ("Toyota", "Innova Crysta"):        ["Toyota Innova Crysta", "Toyota Innova"],
    ("Toyota", "Innova HyCross"):       ["Toyota Innova HyCross", "Toyota Innova"],
    ("Toyota", "Taisor"):               ["Toyota Taisor"],
    ("Toyota", "Camry"):                ["Toyota Camry (XV80)", "Toyota Camry"],
    ("Honda", "City"):                  ["Honda City", "Honda City (sixth generation)"],
    ("Honda", "Elevate"):               ["Honda Elevate", "Honda WR-V (2023)"],
    ("Kia", "Syros"):                   ["Kia Syros"],
    ("Kia", "EV6"):                     ["Kia EV6"],
    ("Volkswagen", "Tiguan"):           ["Volkswagen Tiguan"],
    ("MG", "ZS EV"):                    ["MG ZS EV", "MG ZS"],
    ("MG", "Windsor EV"):               ["MG Windsor EV", "MG Windsor", "Wuling Cloud EV"],
    ("MG", "Hector"):                   ["MG Hector"],
    ("Jeep", "Compass"):                ["Jeep Compass (MP)", "Jeep Compass"],
    ("BMW", "3 Series"):                ["BMW 3 Series (G20)", "BMW 3 Series"],
    ("BMW", "5 Series"):                ["BMW 5 Series (G60)", "BMW 5 Series"],
    ("BMW", "X1"):                      ["BMW X1 (U11)", "BMW X1"],
    ("BMW", "X3"):                      ["BMW X3 (G45)", "BMW X3 (G01)", "BMW X3"],
    ("Audi", "A4"):                     ["Audi A4"],
    ("Audi", "Q3"):                     ["Audi Q3"],
    ("Mercedes-Benz", "C-Class"):       ["Mercedes-Benz C-Class (W206)", "Mercedes-Benz C-Class"],
    ("Mercedes-Benz", "E-Class"):       ["Mercedes-Benz E-Class (W214)", "Mercedes-Benz E-Class"],
    ("Mercedes-Benz", "GLC"):           ["Mercedes-Benz GLC (X254)", "Mercedes-Benz GLC-Class", "Mercedes-Benz GLC"],
}

BRAND_ALIASES = {
    "Maruti Suzuki": ["Maruti Suzuki", "Suzuki"],
}

BAD_FILE_WORDS = re.compile(
    r"interior|engine|logo|badge|dashboard|cockpit|wheel|seat|steering|console|"
    r"emblem|rear view|taillight|headlight|brochure|poster|crash|accident|"
    r"drawing|diagram|svg|map|screenshot|cutaway|battery|charging|speedometer", re.I)


def _api_get(url, params):
    p = dict(params)
    p["format"] = "json"
    p["formatversion"] = 2
    r = requests.get(url, params=p, headers=HEADERS, timeout=10)
    r.raise_for_status()
    return r.json()


def _is_car_page(page):
    """A page qualifies only if it has a photo and its intro describes a car."""
    if not page or page.get("missing") or "thumbnail" not in page:
        return False
    extract = (page.get("extract") or "")
    low = extract.lower()
    if "may refer to" in low or "disambiguation" in low:
        return False
    return bool(CAR_WORDS.search(extract))


def _image_from_titles(titles):
    """Look up many exact Wikipedia titles in one request; return the first valid car image."""
    data = _api_get(WIKI_API, {
        "action": "query", "titles": "|".join(titles[:20]), "redirects": 1,
        "prop": "pageimages|extracts", "pithumbsize": 800, "exintro": 1,
        "explaintext": 1, "exsentences": 2, "exlimit": "max"})
    q = data.get("query", {})
    pages = {p.get("title"): p for p in q.get("pages", [])}
    norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
    redir = {r["from"]: r["to"] for r in q.get("redirects", [])}
    for t in titles:                      # keep OUR priority order
        t = norm.get(t, t)
        t = redir.get(t, t)
        page = pages.get(t)
        if _is_car_page(page):
            return page["thumbnail"]["source"]
    return None


def _image_from_search(brand, model):
    """Wikipedia full-text search; check the top 6 hits instead of just 1."""
    data = _api_get(WIKI_API, {
        "action": "query", "generator": "search", "gsrsearch": f"{brand} {model} car",
        "gsrlimit": 6, "prop": "pageimages|extracts", "pithumbsize": 800,
        "exintro": 1, "explaintext": 1, "exsentences": 2, "exlimit": "max"})
    pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 99))
    key = max(re.findall(r"[A-Za-z0-9]+", model), key=len).lower()
    for p in pages:
        if key in p.get("title", "").lower() and _is_car_page(p):
            return p["thumbnail"]["source"]
    return None


def _image_from_commons(brand, model):
    """Search Wikimedia Commons photos; prefer the NEWEST (year in filename, then upload date)."""
    data = _api_get(COMMONS_API, {
        "action": "query", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": f"{brand} {model} {CURRENT_YEAR - 1}", "gsrlimit": 30,
        "prop": "imageinfo", "iiprop": "url|size|timestamp|mime", "iiurlwidth": 800})
    key = max(re.findall(r"[A-Za-z0-9]+", model), key=len).lower()
    best, best_score = None, None
    for p in data.get("query", {}).get("pages", []):
        title = p.get("title", "")
        info = (p.get("imageinfo") or [None])[0]
        if not info or "jpeg" not in info.get("mime", ""):
            continue
        if BAD_FILE_WORDS.search(title) or key not in title.lower():
            continue
        w, h = info.get("width", 0), info.get("height", 1)
        if w < 1200 or w < h * 1.15:      # want big, landscape, exterior shots
            continue
        years = [int(y) for y in re.findall(r"(20[0-3]\d)", title) if int(y) <= CURRENT_YEAR]
        score = (max(years) if years else 0, info.get("timestamp", ""))
        if best_score is None or score > best_score:
            best, best_score = info.get("thumburl") or info.get("url"), score
    return best


@st.cache_data(ttl=43200, show_spinner=False)
def get_car_image(brand, model):
    """Return (image_url, source_label) or (None, None)."""
    if (brand, model) in CAR_IMAGE_OVERRIDES:
        return CAR_IMAGE_OVERRIDES[(brand, model)], "manual override"

    brands = BRAND_ALIASES.get(brand, [brand])
    titles = list(TITLE_HINTS.get((brand, model), []))
    for b in brands:
        titles += [f"{b} {model}", f"{b} {model} (car)"]
    titles += [f"{model} (car)", model]
    seen, ordered = set(), []
    for t in titles:
        if t not in seen:
            seen.add(t)
            ordered.append(t)

    stages = [
        ("Wikipedia", lambda: _image_from_titles(ordered)),
        ("Wikipedia search", lambda: _image_from_search(brand, model)),
        ("Wikimedia Commons", lambda: _image_from_commons(brand, model)),
    ]
    for label, fn in stages:
        try:
            url = fn()
            if url:
                return url, label
        except Exception:
            continue
    return None, None


# -----------------------------------------------------------------------------
# 4c. AI ADVISOR ENGINE (rule-based insights, works offline)
# -----------------------------------------------------------------------------
def generate_advice(brand, model, fuel, age, kms, owners, value, ex_showroom):
    """Auto-generated buying / selling / negotiation advice from valuation data."""
    cc = MODEL_DATABASE[brand][model][1]
    yearly_km = kms / max(age, 1)
    expected = compute_market_value(ex_showroom, max(age, 1), kms, owners, fuel, cc, brand)
    tips = []

    if value <= expected * 0.95:
        tips.append("🟢 **Deal verdict:** Below typical market value — this looks like a *good deal*.")
    elif value >= expected * 1.05:
        tips.append("🔴 **Deal verdict:** Above typical market range — *negotiate harder* or compare more listings.")
    else:
        tips.append("🟡 **Deal verdict:** Within the normal market range — fair if the condition checks out.")

    if yearly_km > 15000:
        tips.append(f"🔧 **High usage:** {yearly_km:,.0f} km/year (avg is ~10–12k). Use this as leverage to negotiate down.")
    elif yearly_km < 7000 and age > 0:
        tips.append(f"✨ **Low usage:** only {yearly_km:,.0f} km/year — a lightly driven car, slight premium is justified.")

    if owners >= 3:
        tips.append(f"👥 **Multiple owners:** {owners} owners raises transfer & maintenance risk — insist on full service records.")
    elif owners == 2:
        tips.append("👥 **Second owner:** normal, but verify the RC transfer history before paying.")

    if age >= 10:
        tips.append("🛠️ **Age:** 10+ year old car — budget for upcoming major service (suspension, tyres, belts).")

    if fuel == "EV":
        tips.append("🔋 **EV check:** ask for a battery State-of-Health (SOH) report — battery is 30–40% of the car's value.")
    if fuel == "Diesel" and age >= 8:
        tips.append("⚠️ **Diesel rule:** 10+ year old diesels are banned in Delhi-NCR — resale will be region-restricted.")

    rf = BRAND_RETENTION.get(brand, 1.0)
    if rf <= 0.85:
        tips.append("📈 **Resale strength:** this brand holds value exceptionally well — low risk of a bad resale later.")
    elif rf >= 1.08:
        tips.append("📉 **Depreciation note:** luxury cars depreciate steeply — a *certified pre-owned* unit from an authorized dealer is safer.")

    if value / ex_showroom < 0.35:
        tips.append("💰 **Depreciated deep:** the car has already taken its biggest value hits — from here, depreciation is slow. Good long-term hold.")

    tips.append(f"🤝 **Negotiation band:** if buying, open at **₹{value * 0.93:,.2f}L**; if selling, list at **₹{value * 1.06:,.2f}L** and settle near ₹{value:,.2f}L.")
    return tips


# -----------------------------------------------------------------------------
# 4d. LLM CHAT ASSISTANT (optional - Google Gemini free API key)
# -----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are AutoValuate AI, an expert Indian used-car valuation assistant. "
    "Give short, practical advice on pricing, negotiation, inspection and resale. "
    "Use INR Lakh for prices. Be honest about uncertainty."
)


def ask_gemini(api_key, car_context, history, question):
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"gemini-2.0-flash:generateContent?key={api_key}")
    contents = [{"role": "user", "parts": [{"text": car_context}]}]
    for m in history[-6:]:
        contents.append({"role": "user" if m["role"] == "user" else "model",
                         "parts": [{"text": m["content"]}]})
    contents.append({"role": "user", "parts": [{"text": question}]})
    payload = {"system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
               "contents": contents}
    r = requests.post(url, json=payload, timeout=30)
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


# -----------------------------------------------------------------------------
# 5. STREAMLIT UI  (Comic-book look: panels, speech bubbles, POW! bursts, halftone dots)
#    Palette: ink #161625 · paper #FFF4C9 · red #FF3B5C · blue #4DB8FF
#             sun #FFD60A · lime #A6F04D
#    Fonts:   Bangers (headlines) + Comic Neue (body)
# -----------------------------------------------------------------------------
INK, PAPER, LIME, PINK, SKY, SUN = "#161625", "#FFF4C9", "#A6F04D", "#FF3B5C", "#4DB8FF", "#FFD60A"

GENZ_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Bangers&family=Comic+Neue:wght@400;700&display=swap');

    :root { --ink:#161625; --paper:#FFF4C9; --red:#FF3B5C; --blue:#4DB8FF;
            --sun:#FFD60A; --lime:#A6F04D; }

    /* ---------- page: yellowed comic paper with halftone dots ---------- */
    .stApp {
        background-color: var(--paper);
        background-image: radial-gradient(rgba(255,59,92,0.30) 2px, transparent 2.6px);
        background-size: 16px 16px;
        color: var(--ink); font-family: 'Comic Neue', 'Comic Sans MS', cursive, sans-serif;
        font-weight: 700; }
    .block-container { padding-top: 2.2rem; max-width: 1180px; }
    [data-testid="stMarkdownContainer"] { overflow: visible; }

    .stApp p, .stApp li, .stApp label, .stApp span,
    .stApp div[data-testid="stMarkdownContainer"] { color: var(--ink); }
    h1, h2, h3, h4, h5 { font-family: 'Bangers', cursive !important; color: var(--ink) !important;
        letter-spacing: 1.5px; font-weight: 400 !important; }
    .stCaption, [data-testid="stCaptionContainer"] { color: #3b3b55 !important; }

    /* ---------- hero ---------- */
    .main-title { font-family: 'Bangers', cursive; font-size: clamp(3rem, 8vw, 5.8rem);
        line-height: 0.95; letter-spacing: 2px; color: var(--sun);
        -webkit-text-stroke: 4px var(--ink); paint-order: stroke fill;
        text-shadow: 6px 6px 0 var(--ink); margin: 0; }
    .main-title .hl { color: var(--red); display: inline-block; transform: rotate(-3deg); }
    .hero-sub { font-size: 1.2rem; margin: 20px 0 0 0; color: var(--ink); }
    .creator-pill { display: inline-block; margin-top: 16px; background: #fff;
        border: 3px solid var(--ink); border-radius: 6px; padding: 5px 16px;
        font-weight: 700; box-shadow: 4px 4px 0 var(--ink); transform: rotate(-1deg); }

    /* ---------- starburst "sound effect" tags ---------- */
    .burst { position: relative; display: inline-block; padding: 16px 30px;
        filter: drop-shadow(3px 3px 0 var(--ink)); vertical-align: middle; margin-right: 8px; }
    .burst::before, .burst::after { content: ""; position: absolute; z-index: 0;
        clip-path: polygon(50.0% 0.0%, 58.2% 13.9%, 71.7% 5.0%, 73.1% 21.1%, 89.1% 18.8%, 83.3% 33.9%, 98.7% 38.9%, 87.0% 50.0%, 98.7% 61.1%, 83.3% 66.1%, 89.1% 81.2%, 73.1% 78.9%, 71.7% 95.0%, 58.2% 86.1%, 50.0% 100.0%, 41.8% 86.1%, 28.3% 95.0%, 26.9% 78.9%, 10.9% 81.2%, 16.7% 66.1%, 1.3% 61.1%, 13.0% 50.0%, 1.3% 38.9%, 16.7% 33.9%, 10.9% 18.8%, 26.9% 21.1%, 28.3% 5.0%, 41.8% 13.9%); }
    .burst::before { inset: 0; background: var(--ink); }
    .burst::after  { inset: 4px; background: var(--sun); }
    .burst b { position: relative; z-index: 1; font-family: 'Bangers', cursive;
        font-weight: 400; font-size: 1.35rem; letter-spacing: 1px; color: var(--ink); }
    .burst.sfx { position: absolute; top: -30px; right: -14px; transform: rotate(9deg); margin: 0; }
    .burst.red::after  { background: var(--red); }
    .burst.red b       { color: #fff; }
    .burst.blue::after { background: var(--blue); }

    /* ---------- comic panels (cards) ---------- */
    .metric-card { position: relative; background: #fff; border: 4px solid var(--ink);
        border-radius: 6px; padding: 44px 22px 20px 22px; box-shadow: 8px 8px 0 var(--ink);
        min-height: 170px; margin-bottom: 14px; }
    .metric-label { position: absolute; top: -4px; left: -4px; background: var(--sun);
        border: 3px solid var(--ink); padding: 2px 14px; font-family: 'Bangers', cursive;
        font-size: 1.05rem; letter-spacing: 1px; color: var(--ink); }
    .metric-value { font-family: 'Bangers', cursive; font-weight: 400; letter-spacing: 1px;
        font-size: 2.4rem; line-height: 1.1; margin: 4px 0 8px 0; color: var(--ink); }
    .metric-note { font-size: 0.9rem; color: #3b3b55; }

    /* the loud one: the price is a speech bubble */
    .metric-card.hero-price { border-radius: 34px; margin-bottom: 40px;
        background: #fff; transform: rotate(-1.5deg); box-shadow: 9px 9px 0 var(--ink); }
    .metric-card.hero-price .metric-label { top: -16px; left: 26px; background: var(--lime); }
    .metric-card.hero-price .metric-value { font-size: 3.3rem; color: var(--red);
        text-shadow: 3px 3px 0 var(--ink); }
    .metric-card.hero-price::before { content: ""; position: absolute; left: 46px; bottom: -34px;
        border: 18px solid transparent; border-top: 30px solid var(--ink); border-bottom: 0;
        border-left-width: 6px; border-right-width: 30px; }
    .metric-card.hero-price::after { content: ""; position: absolute; left: 50px; bottom: -22px;
        border: 14px solid transparent; border-top: 22px solid #fff; border-bottom: 0;
        border-left-width: 3px; border-right-width: 22px; }
    .metric-card.range .metric-label { background: var(--blue); }
    .metric-card.loss  .metric-label { background: var(--red); color: #fff; }

    .car-info { background: #fff; border: 4px solid var(--ink); border-radius: 6px;
        padding: 22px 26px; box-shadow: 8px 8px 0 var(--ink); }
    .car-info h3 { margin: 0 0 10px 0; font-size: 2.6rem; }
    .chip { display: inline-block; background: var(--paper); border: 3px solid var(--ink);
        border-radius: 4px; padding: 2px 12px; margin: 4px 6px 4px 0;
        font-weight: 700; font-size: 0.9rem; transform: rotate(-1deg); }
    .chip.fuel  { background: var(--lime); }
    .chip.price { background: var(--sun); }

    .photo-fallback { background: #fff; border: 4px dashed var(--ink); border-radius: 6px;
        height: 230px; display: flex; flex-direction: column; align-items: center;
        justify-content: center; text-align: center; padding: 10px; }
    [data-testid="stImage"] img { border: 4px solid var(--ink); border-radius: 4px;
        box-shadow: 8px 8px 0 var(--ink); }

    /* ---------- sidebar ---------- */
    [data-testid="stSidebar"] { background-color: var(--blue);
        background-image: radial-gradient(rgba(255,255,255,0.55) 2px, transparent 2.6px);
        background-size: 12px 12px; border-right: 5px solid var(--ink); }
    [data-testid="stSidebar"] * { color: var(--ink); }
    .sidebar-header { font-family: 'Bangers', cursive; font-size: 2.2rem; letter-spacing: 2px;
        margin-bottom: 10px; -webkit-text-stroke: 0; text-shadow: 3px 3px 0 #fff; }
    .sidebar-sticker { background: var(--sun); border: 3px solid var(--ink); border-radius: 6px;
        padding: 8px 14px; font-weight: 700; box-shadow: 4px 4px 0 var(--ink);
        transform: rotate(1.5deg); display: inline-block; }

    /* inputs: always readable, even in dark mode */
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"], .stNumberInput input, .stTextInput input {
        background: #fff !important; color: var(--ink) !important;
        border: 3px solid var(--ink) !important; border-radius: 6px !important; }
    div[data-baseweb="select"] span, div[data-baseweb="select"] div { color: var(--ink) !important; }
    ul[role="listbox"], div[data-baseweb="popover"] li { background: #fff !important; color: var(--ink) !important; }
    .stRadio label p, .stSlider label p { font-weight: 700; }
    [data-testid="stSlider"] [role="slider"] { background: var(--red) !important; border: 3px solid var(--ink) !important; }

    /* ---------- tips + chat ---------- */
    [data-testid="stExpander"] { background: #fff; border: 4px solid var(--ink) !important;
        border-radius: 6px; box-shadow: 8px 8px 0 var(--ink); }
    [data-testid="stExpander"] summary p { font-family: 'Bangers', cursive; font-size: 1.5rem;
        letter-spacing: 1px; font-weight: 400; }
    [data-testid="stChatMessage"] { background: #fff; border: 3px solid var(--ink);
        border-radius: 24px; box-shadow: 4px 4px 0 var(--ink); }
    .stButton > button { background: var(--red); color: #fff; font-family: 'Bangers', cursive;
        letter-spacing: 1px; border: 3px solid var(--ink); border-radius: 6px;
        box-shadow: 4px 4px 0 var(--ink); }
    .stButton > button:active { transform: translate(3px, 3px); box-shadow: 1px 1px 0 var(--ink); }

    .section-tag { display: inline-block; background: var(--sun); border: 3px solid var(--ink);
        padding: 2px 16px; font-family: 'Bangers', cursive; font-size: 1.6rem; letter-spacing: 1.5px;
        box-shadow: 4px 4px 0 var(--ink); transform: rotate(-1deg); margin: 8px 0 12px 0; color: var(--ink); }
    .section-tag * { color: var(--ink) !important; }
    hr { border-top: 5px double var(--ink) !important; opacity: 1 !important; }

    @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
    @media (max-width: 640px) {
        .metric-card.hero-price, .chip, .creator-pill, .section-tag { transform: none; }
        .burst.sfx { right: 4px; }
        .main-title .hl { transform: none; }
    }
</style>
"""


def style_fig(fig):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        font=dict(family="Comic Neue, Comic Sans MS, sans-serif", color=INK, size=14),
        margin=dict(l=20, r=20, t=20, b=20), height=340)
    fig.update_xaxes(gridcolor="#EADFB0", linecolor=INK, linewidth=2, zeroline=False)
    fig.update_yaxes(gridcolor="#EADFB0", linecolor=INK, linewidth=2, zeroline=False)
    return fig


def main():
    st.set_page_config(
        page_title="AutoValuate AI | What's your car worth?",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(GENZ_CSS, unsafe_allow_html=True)

    with st.spinner("Inking the price panels..."):
        model, feature_cols, test_r2 = train_valuation_engine()

    # ---------------- Sidebar ----------------
    st.sidebar.markdown('<div class="sidebar-header">Your car 🚗</div>', unsafe_allow_html=True)

    brand = st.sidebar.selectbox("Brand", list(MODEL_DATABASE.keys()))
    model_name = st.sidebar.selectbox("Model", list(MODEL_DATABASE[brand].keys()))
    ex_showroom, engine_cc, available_fuels = MODEL_DATABASE[brand][model_name]

    fuel = st.sidebar.radio("Fuel", available_fuels, horizontal=True)
    registration_year = st.sidebar.slider("Registration year", 2010, CURRENT_YEAR, 2021)
    age = max(0, CURRENT_YEAR - registration_year)
    kms_driven = st.sidebar.number_input("Kilometers driven", min_value=500,
                                         max_value=400000, value=42000, step=2500)
    owners = st.sidebar.radio("Previous owners", [1, 2, 3, 4], horizontal=True,
                              disabled=(age == 0), index=0)

    custom_img_url = st.sidebar.text_input("🖼️ Your own photo link (optional)",
                                           placeholder="Paste a direct car photo link (.jpg/.png)")

    st.sidebar.markdown("---")
    st.sidebar.markdown('<div class="sidebar-sticker">Built by Shreyansh Pandey ✌️</div>',
                        unsafe_allow_html=True)
    st.sidebar.markdown("")
    st.sidebar.caption(f"RandomForest v3.5 · real-model database · live photos · accuracy (test R²) {test_r2:.1%}")
    gemini_key = st.sidebar.text_input("🔑 Gemini API key (optional, turns on chat)",
                                       type="password", placeholder="Free key at aistudio.google.com")

    # ---------------- Prediction ----------------
    predicted_valuation = predict_price(model, feature_cols, age, kms_driven,
                                        engine_cc, ex_showroom, owners, fuel)

    # ---------------- Hero ----------------
    st.markdown("""
    <div class="main-title">WHAT'S YOUR RIDE<br><span class="hl">REALLY</span> WORTH?</div>
    <p class="hero-sub"><span class="burst"><b>POW!</b></span> Pick your car on the left. The AI drops its resale price in seconds.</p>
    <span class="creator-pill">✏️ Created by Shreyansh Pandey</span>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if custom_img_url.strip():
        img_url, img_src = custom_img_url.strip(), "custom URL"
    else:
        img_url, img_src = get_car_image(brand, model_name)

    img_col, info_col = st.columns([1, 2.2], gap="large")
    with img_col:
        if img_url:
            try:
                st.image(img_url, use_container_width=True,
                         caption=f"{brand} {model_name} (photo: {img_src})")
            except Exception:
                img_url = None
        if not img_url:
            st.markdown(
                f'<div class="photo-fallback"><div style="font-size:3.5rem;">🚗</div>'
                f'<b>{brand} {model_name}</b>'
                f'<span style="font-size:0.8rem;color:#4b4560;">No photo found. Paste a link in the sidebar.</span>'
                f'</div>', unsafe_allow_html=True)
    with info_col:
        cc_text = f"{engine_cc} cc" if engine_cc else "Electric motor"
        st.markdown(f"""
        <div class="car-info">
            <h3>{brand} {model_name}</h3>
            <span class="chip fuel">{fuel}</span>
            <span class="chip">{cc_text}</span>
            <span class="chip">Reg. {registration_year} · {age} yr old</span>
            <span class="chip">{kms_driven:,} km</span>
            <span class="chip">{owners} owner{'s' if owners > 1 else ''}</span><br>
            <span class="chip price">Ex-showroom ₹{ex_showroom:,.2f} L</span>
            <span class="chip price">On-road ≈ ₹{ex_showroom * 1.12:,.2f} L</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    dep_pct = max(0.0, (1 - predicted_valuation / ex_showroom) * 100)

    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown(f"""
        <div class="metric-card hero-price">
            <span class="metric-label">Estimated market value</span><span class="burst sfx"><b>KA-CHING!</b></span>
            <div class="metric-value">₹{predicted_valuation:,.2f} Lakh</div>
            <div class="metric-note">Model accuracy on test data: {test_r2:.1%}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card range">
            <span class="metric-label">Fair trade-in range</span><span class="burst sfx blue"><b>DEAL!</b></span>
            <div class="metric-value" style="font-size:1.7rem;">₹{predicted_valuation*0.93:,.2f}L to ₹{predicted_valuation*1.07:,.2f}L</div>
            <div class="metric-note">Market swing of ±7%</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card loss">
            <span class="metric-label">Value lost so far</span><span class="burst sfx red"><b>OUCH!</b></span>
            <div class="metric-value">-{dep_pct:.1f}%</div>
            <div class="metric-note">vs ex-showroom ₹{ex_showroom:.2f}L</div>
        </div>
        """, unsafe_allow_html=True)

    c4, c5 = st.columns(2, gap="large")
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <span class="metric-label">New car price (ex-showroom)</span>
            <div class="metric-value">₹{ex_showroom:,.2f} Lakh</div>
            <div class="metric-note">Latest official price from the model database</div>
        </div>
        """, unsafe_allow_html=True)
    with c5:
        st.markdown(f"""
        <div class="metric-card">
            <span class="metric-label">New car price (on-road)</span>
            <div class="metric-value">₹{ex_showroom * 1.12:,.2f} Lakh</div>
            <div class="metric-note">Adds RTO, insurance and taxes (about +12%)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ---------------- Charts ----------------
    chart_left, chart_right = st.columns([1.2, 0.8], gap="large")

    with chart_left:
        st.markdown('<div class="section-tag">📈 Where the price is headed</div>', unsafe_allow_html=True)
        future_years = [CURRENT_YEAR + i for i in range(6)]
        future_rates = [0.10, 0.10, 0.09, 0.08, 0.07]
        curve, v = [], predicted_valuation
        for r in future_rates:
            v *= (1 - r)
            curve.append(v)
        curve = [predicted_valuation] + curve

        fig_resale = go.Figure()
        fig_resale.add_trace(go.Scatter(
            x=future_years, y=curve, mode="lines+markers", name="Resale value",
            line=dict(color=INK, width=4),
            marker=dict(size=13, color=PINK, line=dict(color=INK, width=3))))
        fig_resale = style_fig(fig_resale)
        fig_resale.update_layout(xaxis_title="Year", yaxis_title="Price (₹ Lakh)")
        st.plotly_chart(fig_resale, use_container_width=True)

    with chart_right:
        st.markdown('<div class="section-tag">📊 What moves the price</div>', unsafe_allow_html=True)
        importance_df = pd.DataFrame({
            "Feature": ["Vehicle Age", "KMs Driven", "Engine CC", "Ex-Showroom Price", "Owners"]
                        + [c for c in feature_cols if c.startswith("fuel_")],
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=True)

        fig_imp = px.bar(importance_df, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale=[SUN, PINK])
        fig_imp.update_traces(marker_line_color=INK, marker_line_width=2)
        fig_imp = style_fig(fig_imp)
        fig_imp.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    # ---------------- AI Assistant ----------------
    st.divider()
    st.markdown('<div class="section-tag">🤖 Ask the AI</div>', unsafe_allow_html=True)

    with st.expander("📋 Quick tips for this car", expanded=True):
        for tip in generate_advice(brand, model_name, fuel, age, kms_driven,
                                   owners, predicted_valuation, ex_showroom):
            st.markdown(f"- {tip}")

    if gemini_key:
        st.markdown("###### 💬 Chat about this car")
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        car_context = (f"Car being evaluated: {brand} {model_name}, {fuel}, "
                       f"{age} years old, {kms_driven:,} km, {owners} owner(s). "
                       f"Ex-showroom ₹{ex_showroom:.2f}L. Estimated current market value "
                       f"₹{predicted_valuation:.2f}L. Test R²={test_r2:.1%}.")
        for m in st.session_state.chat_history:
            st.chat_message(m["role"]).write(m["content"])
        question = st.chat_input("e.g. Is this a fair price? What should I check before buying?")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.spinner("Thinking..."):
                try:
                    answer = ask_gemini(gemini_key, car_context,
                                        st.session_state.chat_history[:-1], question)
                except Exception as e:
                    answer = (f"⚠️ Could not reach the Gemini API ({e}). "
                              "Check that the API key is valid and has quota.")
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()
    else:
        st.caption("💡 Add a free Gemini API key in the sidebar to chat with the assistant "
                   "(aistudio.google.com → Get API key).")


if __name__ == "__main__":
    main()
