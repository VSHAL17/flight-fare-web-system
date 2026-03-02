from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel
import joblib
import os
import pandas as pd
from starlette.middleware.sessions import SessionMiddleware
import httpx
import urllib.parse
from datetime import datetime, date
from pydantic import BaseModel
from typing import Optional

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join("ml", "artifacts", "model.joblib"))
DATA_PATH = os.environ.get("FLIGHT_DATA_PATH", os.path.join("storage", "app", "data", "Clean_Dataset.csv"))
SESSION_SECRET = os.environ.get("SESSION_SECRET", "change-me-dev-secret")
AUTH_USERNAME = os.environ.get("AUTH_USERNAME", "admin")
AUTH_PASSWORD = os.environ.get("AUTH_PASSWORD", "admin123")

# Google OAuth Configuration
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
GOOGLE_REDIRECT_URI = "http://127.0.0.1:8001/auth/callback"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"

app = FastAPI(title="Flight Fare Prediction API")
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET)


def _is_logged_in(request: Request) -> bool:
    return bool(request.session.get("user"))


class PredictRequest(BaseModel):
    airline: str
    source_city: str
    destination_city: str
    clazz: str
    departure_time: str
    stops: int
    departure_date: date
    passengers: int
    trip_type: str  # 👈 new field: "oneway" or "twoway"
    return_date: Optional[date] = None


class PredictResponse(BaseModel):
    trip_type: str
    predicted_departure_price: float
    predicted_return_price: Optional[float] = None
    total_price: float
    holiday_depart: Optional[str] = None
    holiday_return: Optional[str] = None


def load_model():
	if not os.path.exists(MODEL_PATH):
		raise RuntimeError(f"Model not found at {MODEL_PATH}. Train first.")
	return joblib.load(MODEL_PATH)


# Duration lookup globals
_duration_lookup = None
_duration_lookup_levels = [
    ["airline", "source_city", "destination_city", "stops"],
    ["source_city", "destination_city", "stops"],
    ["source_city", "destination_city"],
]
_default_duration_min = 120.0


def _duration_to_minutes(value) -> float:
    try:
        return float(value) * 60.0
    except Exception:
        return float("nan")


def _build_duration_lookup():
    global _duration_lookup, _default_duration_min
    if not os.path.exists(DATA_PATH):
        print(f"Warning: Data path not found for duration lookup: {DATA_PATH}")
        _duration_lookup = {}
        _default_duration_min = 120.0
        return
    print(f"Building duration lookup from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    # Normalize columns
    df.columns = [c.strip().lower() for c in df.columns]
    if "duration" in df.columns and "duration_min" not in df.columns:
        df["duration_min"] = df["duration"].apply(_duration_to_minutes)
    if "duration_min" not in df.columns:
        raise RuntimeError("Dataset does not contain duration or duration_min column")
    # Ensure required cols exist
    for c in ["airline", "source_city", "destination_city", "stops"]:
        if c not in df.columns:
            raise RuntimeError(f"Dataset missing required column: {c}")
    df = df.dropna(subset=["duration_min"]).copy()
    _default_duration_min = float(df["duration_min"].median()) if not df.empty else 120.0
    lookup = {}
    # Build multi-level lookups
    for keys in _duration_lookup_levels:
        grp = df.groupby(keys)["duration_min"].median().reset_index()
        for _, row in grp.iterrows():
            key = tuple(row[k] for k in keys)
            lookup[(tuple(keys), key)] = float(row["duration_min"])
    _duration_lookup = lookup


def _estimate_duration_min(airline: str, source_city: str, destination_city: str, stops: int) -> float:
    if not _duration_lookup:
        return _default_duration_min
    candidates = [
        (["airline", "source_city", "destination_city", "stops"], (airline, source_city, destination_city, stops)),
        (["source_city", "destination_city", "stops"], (source_city, destination_city, stops)),
        (["source_city", "destination_city"], (source_city, destination_city)),
    ]
    for keys, key in candidates:
        val = _duration_lookup.get((tuple(keys), key))
        if val is not None:
            return float(val)
    return _default_duration_min


model = None


@app.on_event("startup")
async def startup_event():
    global model
    model = load_model()
    _build_duration_lookup()

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    # Always redirect to login - no persistent sessions
    return RedirectResponse(url="/login", status_code=302)


@app.get("/predict-page", response_class=HTMLResponse)
async def prediction_page(request: Request):
    # Check if user is logged in for this session only
    if not _is_logged_in(request):
        return RedirectResponse(url="/login", status_code=302)
    
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Flight Fare Prediction</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: #f5f7fa;
                color: #2d3748;
                line-height: 1.6;
            }
            
            .header {
                background: white;
                padding: 1rem 2rem;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                border-bottom: 1px solid #e2e8f0;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            
            .logo {
                display: flex;
                align-items: center;
                gap: 0.5rem;
                font-size: 1.5rem;
                font-weight: 700;
                color: #2b6cb0;
            }
            
            .logo-icon {
                width: 32px;
                height: 32px;
                background: #2b6cb0;
                border-radius: 6px;
                display: flex;
                align-items: center;
                justify-content: center;
                color: white;
                font-weight: bold;
            }
            
            .system-title {
                color: #4a5568;
                font-size: 1.1rem;
            }
            
            .user-info {
                display: flex;
                align-items: center;
                gap: 0.75rem;
                color: #4a5568;
            }
            
            .user-avatar {
                width: 36px;
                height: 36px;
                background: #2b6cb0;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                color: white;
                font-weight: bold;
                font-size: 0.9rem;
            }
            
            .logout-btn {
                background: #e53e3e;
                color: white;
                border: none;
                padding: 0.5rem 1rem;
                border-radius: 6px;
                cursor: pointer;
                font-size: 0.9rem;
                text-decoration: none;
                transition: background 0.2s;
            }
            
            .logout-btn:hover {
                background: #c53030;
            }
            
            .main-container {
                display: flex;
                min-height: calc(100vh - 80px);
            }
            
            .sidebar {
                width: 280px;
                background: white;
                border-right: 1px solid #e2e8f0;
                padding: 2rem 0;
                box-shadow: 2px 0 4px rgba(0,0,0,0.05);
            }
            
            .sidebar-logo {
                padding: 0 2rem 2rem;
                border-bottom: 1px solid #e2e8f0;
                margin-bottom: 2rem;
            }
            
            .nav-item {
                padding: 0.75rem 2rem;
                display: flex;
                align-items: center;
                gap: 0.75rem;
                color: #4a5568;
                text-decoration: none;
                transition: all 0.2s;
                border-left: 3px solid transparent;
            }
            
            .nav-item:hover {
                background: #f7fafc;
                color: #2b6cb0;
            }
            
            .nav-item.active {
                background: #ebf8ff;
                color: #2b6cb0;
                border-left-color: #2b6cb0;
            }
            
            .nav-icon {
                width: 20px;
                height: 20px;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            
            .content-area {
                flex: 1;
                padding: 2rem;
                background: #f5f7fa;
            }
            
            .page-title {
                font-size: 2rem;
                font-weight: 700;
                color: #2d3748;
                margin-bottom: 0.5rem;
            }
            
            .page-subtitle {
                color: #718096;
                margin-bottom: 2rem;
                font-size: 1rem;
            }
            
            .prediction-card {
                background: white;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                padding: 2rem;
                margin-bottom: 2rem;
            }
            
            .card-title {
                font-size: 1.25rem;
                font-weight: 600;
                color: #2d3748;
                margin-bottom: 1.5rem;
                padding-bottom: 1rem;
                border-bottom: 1px solid #e2e8f0;
            }
            
            .form-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 1.5rem;
                margin-bottom: 2rem;
            }
            
            .form-group {
                margin-bottom: 1rem;
            }
            
            label {
                display: block;
                margin-bottom: 0.5rem;
                font-weight: 600;
                color: #4a5568;
                font-size: 0.9rem;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }
            
            input, select {
                width: 100%;
                padding: 0.75rem;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
                font-size: 0.95rem;
                transition: all 0.2s;
                background: white;
            }
            
            input:focus, select:focus {
                outline: none;
                border-color: #2b6cb0;
                box-shadow: 0 0 0 3px rgba(43, 108, 176, 0.1);
            }
            
            .submit-section {
                text-align: center;
                padding-top: 1rem;
                border-top: 1px solid #e2e8f0;
            }
            
            .submit-btn {
                background: #2b6cb0;
                color: white;
                padding: 1rem 3rem;
                border: none;
                border-radius: 6px;
                font-size: 1rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.2s;
                min-width: 200px;
            }
            
            .submit-btn:hover {
                background: #2c5282;
                transform: translateY(-1px);
                box-shadow: 0 4px 8px rgba(43, 108, 176, 0.2);
            }
            
            .submit-btn:disabled {
                background: #a0aec0;
                cursor: not-allowed;
                transform: none;
                box-shadow: none;
            }
            
            .result-card {
                background: white;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                padding: 2rem;
                text-align: center;
                display: none;
                border-left: 4px solid #2b6cb0;
            }
            
            .result-card.show {
                display: block;
            }
            
            .result-title {
                font-size: 1.25rem;
                font-weight: 600;
                color: #2d3748;
                margin-bottom: 1rem;
            }
            
            .predicted-price {
                font-size: 3rem;
                font-weight: 700;
                color: #2b6cb0;
                margin: 1rem 0;
                text-shadow: 0 2px 4px rgba(43, 108, 176, 0.1);
            }
            
            .result-description {
                color: #718096;
                font-size: 0.95rem;
            }
            
            .loading {
                text-align: center;
                color: #2b6cb0;
                font-style: italic;
                padding: 2rem;
                background: white;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                margin-bottom: 2rem;
                display: none;
            }
            
            .loading.show {
                display: block;
            }
            
            .spinner {
                display: inline-block;
                width: 20px;
                height: 20px;
                border: 2px solid #e2e8f0;
                border-radius: 50%;
                border-top-color: #2b6cb0;
                animation: spin 1s ease-in-out infinite;
                margin-right: 0.5rem;
            }
            
            @keyframes spin {
                to { transform: rotate(360deg); }
            }
            
            @media (max-width: 768px) {
                .main-container {
                    flex-direction: column;
                }
                
                .sidebar {
                    width: 100%;
                    border-right: none;
                    border-bottom: 1px solid #e2e8f0;
                }
                
                .form-grid {
                    grid-template-columns: 1fr;
                }
                
                .header {
                    padding: 1rem;
                }
                
                .content-area {
                    padding: 1rem;
                }
            }
        </style>
    </head>
    <body>
        <div class="header">
            <div class="logo">
                <span class="logo-icon">🛫</span>
                <span class="system-title">Flight Fare Predictor</span>
            </div>
            <div class="user-info">
                <span class="user-avatar">U</span>
                <span>Welcome, User</span>
                <a href="/logout" class="logout-btn">Logout</a>
            </div>
        </div>
        
        <div class="main-container">
            <div class="sidebar">
                <div class="sidebar-logo">
                    <h2>Flight Fare</h2>
                </div>
                <nav>
                    <a href="#" class="nav-item active">
                        <span class="nav-icon">🏠</span>
                        Home
                    </a>
                    <a href="#" class="nav-item">
                        <span class="nav-icon">📊</span>
                        Analytics
                    </a>
                    <a href="#" class="nav-item">
                        <span class="nav-icon">⚙️</span>
                        Settings
                    </a>
                </nav>
            </div>
            
            <div class="content-area">
                <h1 class="page-title">✈️ Flight Fare Prediction</h1>
                <p class="page-subtitle">Enter flight details to predict the fare.</p>
                
                <div class="prediction-card">
    <h2 class="card-title">Predict Flight Fare</h2>
    <form id="predictionForm">
        <!-- Trip type selection -->
        <div class="form-group">
            <label for="trip_type">Trip Type</label>
            <select id="trip_type" name="trip_type" onchange="toggleReturnDate()" required>
                <option value="oneway">One Way</option>
                <option value="twoway">Two Way</option>
            </select>
        </div>

        <div class="form-grid">
            <div class="form-group">
                <label for="airline">Airline</label>
                <select id="airline" name="airline" required>
                    <option value="">Select Airline</option>
                    <option value="IndiGo">IndiGo</option>
                    <option value="Air India">Air India</option>
                    <option value="SpiceJet">SpiceJet</option>
                    <option value="Vistara">Vistara</option>
                    <option value="GoAir">GoAir</option>
                    <option value="AirAsia">AirAsia</option>
                </select>
            </div>
            
            <div class="form-group">
                <label for="source_city">Source City</label>
                <select id="source_city" name="source_city" required>
                    <option value="">Select Source</option>
                    <option value="Delhi">Delhi</option>
                    <option value="Mumbai">Mumbai</option>
                    <option value="Bangalore">Bangalore</option>
                    <option value="Kolkata">Kolkata</option>
                    <option value="Chennai">Chennai</option>
                    <option value="Hyderabad">Hyderabad</option>
                </select>
            </div>
        </div>
        
        <div class="form-grid">
            <div class="form-group">
                <label for="destination_city">Destination City</label>
                <select id="destination_city" name="destination_city" required>
                    <option value="">Select Destination</option>
                    <option value="Delhi">Delhi</option>
                    <option value="Mumbai">Mumbai</option>
                    <option value="Bangalore">Bangalore</option>
                    <option value="Kolkata">Kolkata</option>
                    <option value="Chennai">Chennai</option>
                    <option value="Hyderabad">Hyderabad</option>
                </select>
            </div>
            
            <div class="form-group">
                <label for="clazz">Class</label>
                <select id="clazz" name="clazz" required>
                    <option value="">Select Class</option>
                    <option value="Economy">Economy</option>
                    <option value="Business">Business</option>
                    <option value="First">First</option>
                </select>
            </div>
        </div>

       

        
        <div class="form-grid">
            <div class="form-group">
                <label for="departure_time">Departure Time</label>
                <select id="departure_time" name="departure_time" required>
                    <option value="">Select Time</option>
                    <option value="Early_Morning">Early Morning</option>
                    <option value="Morning">Morning</option>
                    <option value="Afternoon">Afternoon</option>
                    <option value="Evening">Evening</option>
                    <option value="Night">Night</option>
                    <option value="Late_Night">Late Night</option>
                </select>
            </div>
            
            <div class="form-group">
                <label for="stops">Number of Stops</label>
                <select id="stops" name="stops" required>
                    <option value="">Select Stops</option>
                    <option value="0">Non-stop</option>
                    <option value="1">1 Stop</option>
                    <option value="2">2+ Stops</option>
                </select>
            </div>
        </div>
        
        <div class="form-grid">
            <div class="form-group">
                <label for="departure_date">Departure Date</label>
                <input type="date" id="departure_date" name="departure_date" required>
            </div>

            <!-- Return date hidden until Two Way is selected -->
            <div class="form-group" id="return_date_group" style="display:none;">
                <label for="return_date">Return Date</label>
                <input type="date" id="return_date" name="return_date">
            </div>

            <div class="form-group">
                <label for="passengers">Passengers</label>
                <input type="number" id="passengers" name="passengers" min="1" max="9" value="1" required>
            </div>
        </div>
        
        <div class="submit-section">
            <button type="submit" id="submitBtn" class="submit-btn">🚀 Predict Fare</button>
        </div>
    </form>
</div>

<script>
function toggleReturnDate() {
    const tripType = document.getElementById("trip_type").value;
    const returnGroup = document.getElementById("return_date_group");
    returnGroup.style.display = (tripType === "twoway") ? "block" : "none";
}
</script>

                
                <div class="result-card" id="result" style="display:none;">
    <h3 class="result-title">Predicted Flight Fare</h3>
    <p class="predicted-price" id="departure_price"></p>
    <p class="predicted-price" id="return_price"></p>
    <p class="predicted-price" id="total_price"></p>
    <p class="result-description">
        This is an estimate based on current market conditions and historical data.
    </p>
</div>


                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    🤖 AI is calculating your fare...
                </div>
            </div>
        </div>
        
       <script>
document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const submitBtn = document.getElementById('submitBtn');
    const loading = document.getElementById('loading');
    const result = document.getElementById('result');
    
    // Show loading, hide result
    submitBtn.disabled = true;
    loading.classList.add('show');
    result.style.display = "none";

    // Get form data
    const formData = {
        airline: document.getElementById('airline').value,
        source_city: document.getElementById('source_city').value,
        destination_city: document.getElementById('destination_city').value,
        clazz: document.getElementById('clazz').value,
        departure_time: document.getElementById('departure_time').value,
        stops: parseInt(document.getElementById('stops').value),
        departure_date: document.getElementById('departure_date').value,
        passengers: parseInt(document.getElementById('passengers').value),
        trip_type: document.getElementById('trip_type').value,
        return_date: document.getElementById('return_date').value || null
    };
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(formData)
        });
        
        if (response.ok) {
            const data = await response.json();

            // Fill in results
            document.getElementById('departure_price').textContent =
                `Departure Price: ₹${data.predicted_departure_price.toFixed(2)} per passenger`;
            
            if (data.predicted_return_price !== null) {
                document.getElementById('return_price').textContent =
                    `Return Price: ₹${data.predicted_return_price.toFixed(2)} per passenger`;
            } else {
                document.getElementById('return_price').textContent = "";
            }

            document.getElementById('total_price').textContent =
                `Total for ${formData.passengers} passenger(s): ₹${data.total_price.toFixed(2)}`;
            
            // Show result card
            result.style.display = "block";
        } else {
            const errorData = await response.json();
            alert('Error: ' + errorData.detail);
        }
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        loading.classList.remove('show');
        submitBtn.disabled = false;
    }
});
</script>




    </body>
    </html>
    """



HOLIDAYS = {
    "2025-01-26": "Republic Day",
    "2025-03-13": "Holi",
    "2025-08-15": "Independence Day",
    "2025-10-20": "Diwali",
    "2025-12-25": "Christmas",
}

from datetime import datetime
from fastapi import HTTPException

@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    try:
        today = datetime.today().date()

        # --- Departure (always required) ---
        days_left_departure = (req.departure_date - today).days
        route_key = (req.source_city, req.destination_city)
        duration = _duration_lookup.get(route_key, 120.0)

        X_depart = pd.DataFrame([[  
            req.airline,
            req.source_city,
            req.destination_city,
            req.clazz,
            req.departure_time,
            req.stops,
            days_left_departure,
            duration
        ]], columns=[
            "airline",
            "source_city",
            "destination_city",
            "class",
            "departure_time",
            "stops",
            "days_left",
            "duration_min"
        ])

        pred_depart = float(model.predict(X_depart)[0])

        # Holiday check
        holiday_depart = None
        if str(req.departure_date) in HOLIDAYS:
            holiday_depart = HOLIDAYS[str(req.departure_date)]
            pred_depart *= 1.2  # add surge if holiday

        # Base total (for departure only)
        total_price = pred_depart * req.passengers

        # --- If trip is Two-way, also predict Return ---
        pred_return = None
        holiday_return = None

        if req.trip_type == "twoway" and req.return_date:
            days_left_return = (req.return_date - today).days
            route_key_return = (req.destination_city, req.source_city)  # swap
            duration_return = _duration_lookup.get(route_key_return, 120.0)

            X_return = pd.DataFrame([[  
                req.airline,
                req.destination_city,
                req.source_city,
                req.clazz,
                req.departure_time,  # can later add return_time field
                req.stops,
                days_left_return,
                duration_return
            ]], columns=[
                "airline",
                "source_city",
                "destination_city",
                "class",
                "departure_time",
                "stops",
                "days_left",
                "duration_min"
            ])

            pred_return = float(model.predict(X_return)[0])

            if str(req.return_date) in HOLIDAYS:
                holiday_return = HOLIDAYS[str(req.return_date)]
                pred_return *= 1.2

            total_price += pred_return * req.passengers

        # --- Return response ---
        return {
            "trip_type": req.trip_type,
            "predicted_departure_price": pred_depart,
            "predicted_return_price": pred_return,
            "total_price": total_price,
            "holiday_depart": holiday_depart,
            "holiday_return": holiday_return
        }

    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")









@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    error = request.query_params.get("error")
    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Login - Flight Fare Predictor</title>
        <style>
            * {{
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }}
            
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: #f8fafc;
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
            }}
            
            .container {{
                width: 100%;
                max-width: 480px;
            }}
            
            .system-header {{
                text-align: center;
                margin-bottom: 3rem;
            }}
            
            .system-logo {{
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 1rem;
                margin-bottom: 1.5rem;
            }}
            
            .logo-icon {{
                width: 56px;
                height: 56px;
                background: #1e40af;
                border-radius: 12px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 24px;
                color: white;
                box-shadow: 0 4px 12px rgba(30, 64, 175, 0.15);
            }}
            
            .system-title {{
                font-size: 2.25rem;
                font-weight: 700;
                color: #1e293b;
                margin-bottom: 0.5rem;
            }}
            
            .system-subtitle {{
                font-size: 1rem;
                color: #64748b;
                font-weight: 500;
            }}
            
            .login-card {{
                background: white;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 2.5rem;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05), 0 1px 3px rgba(0, 0, 0, 0.1);
            }}
            
            .login-header {{
                text-align: center;
                margin-bottom: 2rem;
            }}
            
            .login-title {{
                font-size: 1.5rem;
                font-weight: 600;
                color: #1e293b;
                margin-bottom: 0.5rem;
            }}
            
            .login-subtitle {{
                color: #64748b;
                font-size: 0.95rem;
                line-height: 1.5;
            }}
            
            .google-btn {{
                width: 100%;
                background: #4285f4;
                color: white;
                border: none;
                padding: 0.875rem;
                border-radius: 8px;
                font-weight: 500;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 0.75rem;
                font-size: 1rem;
                transition: background-color 0.2s ease;
                text-decoration: none;
                margin-bottom: 1.5rem;
            }}
            
            .google-btn:hover {{
                background: #3367d6;
            }}
            
            .google-icon {{
                width: 20px;
                height: 20px;
                background: white;
                border-radius: 4px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 14px;
                font-weight: bold;
                color: #4285f4;
            }}
            
            .divider {{
                margin: 1.5rem 0;
                display: flex;
                align-items: center;
                color: #94a3b8;
                font-size: 0.875rem;
                font-weight: 500;
            }}
            
            .divider::before,
            .divider::after {{
                content: '';
                flex: 1;
                height: 1px;
                background: #e2e8f0;
            }}
            
            .divider::before {{
                margin-right: 1rem;
            }}
            
            .divider::after {{
                margin-left: 1rem;
            }}
            
            .form-group {{
                margin-bottom: 1.5rem;
                text-align: left;
            }}
            
            label {{
                display: block;
                margin-bottom: 0.5rem;
                color: #374151;
                font-weight: 500;
                font-size: 0.875rem;
            }}
            
            input {{
                width: 100%;
                padding: 0.75rem;
                background: white;
                border: 1px solid #d1d5db;
                border-radius: 6px;
                font-size: 1rem;
                color: #1f2937;
                transition: border-color 0.2s ease, box-shadow 0.2s ease;
            }}
            
            input::placeholder {{
                color: #9ca3af;
            }}
            
            input:focus {{
                outline: none;
                border-color: #1e40af;
                box-shadow: 0 0 0 3px rgba(30, 64, 175, 0.1);
            }}
            
            .submit-btn {{
                width: 100%;
                background: #1e40af;
                color: white;
                border: none;
                padding: 0.875rem;
                border-radius: 8px;
                font-size: 1rem;
                font-weight: 500;
                cursor: pointer;
                transition: background-color 0.2s ease;
                margin-top: 0.5rem;
            }}
            
            .submit-btn:hover {{
                background: #1e3a8a;
            }}
            
            .error {{
                color: #dc2626;
                background: #fef2f2;
                border: 1px solid #fecaca;
                padding: 0.875rem;
                border-radius: 6px;
                margin-bottom: 1.5rem;
                display: {'block' if error else 'none'};
                font-size: 0.875rem;
                font-weight: 500;
            }}
            
            .system-footer {{
                text-align: center;
                margin-top: 2rem;
                color: #6b7280;
                font-size: 0.875rem;
            }}
            
            .status-indicator {{
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.5rem 0.75rem;
                background: #f0fdf4;
                border: 1px solid #bbf7d0;
                border-radius: 6px;
                color: #166534;
                font-weight: 500;
            }}
            
            .status-dot {{
                width: 6px;
                height: 6px;
                background: #16a34a;
                border-radius: 50%;
            }}
            
            @media (max-width: 480px) {{
                .container {{
                    margin: 10px;
                }}
                
                .login-card {{
                    padding: 2rem 1.5rem;
                }}
                
                .system-title {{
                    font-size: 2rem;
                }}
                
                .login-title {{
                    font-size: 1.375rem;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="system-header">
                <div class="system-logo">
                    <span class="logo-icon">✈️</span>
                </div>
                <h1 class="system-title">Flight Fare Predictor</h1>
                <p class="system-subtitle">Enterprise AI-Powered Flight Cost Analysis</p>
            </div>
            
            <div class="login-card">
                <div class="login-header">
                    <h2 class="login-title">System Access</h2>
                    <p class="login-subtitle">Authenticate to access the prediction dashboard</p>
                </div>
                
                <div class="error">Authentication failed. Please verify your credentials and try again.</div>
                
                <a href="/auth/google" class="google-btn">
                    <span class="google-icon">G</span>
                    Sign in with Google
                </a>
                
                <div class="divider">or</div>
                
                <form method="post" action="/login">
                    <div class="form-group">
                        <label for="username">Username</label>
                        <input id="username" name="username" autocomplete="username" required placeholder="Enter your username" />
                    </div>
                    
                    <div class="form-group">
                        <label for="password">Password</label>
                        <input id="password" name="password" type="password" autocomplete="current-password" required placeholder="Enter your password" />
                    </div>
                    
                    <button type="submit" class="submit-btn">Sign In</button>
                </form>
            </div>
            
            <div class="system-footer">
                <div class="status-indicator">
                    <span class="status-dot"></span>
                    System Online
                </div>
            </div>
        </div>
    </body>
    </html>
    """


@app.post("/login")
async def login_submit(request: Request):
    form = await request.form()
    username = (form.get("username") or "").strip()
    password = (form.get("password") or "").strip()
    if username == AUTH_USERNAME and password == AUTH_PASSWORD:
        request.session["user"] = username
        return RedirectResponse(url="/predict-page", status_code=302)
    return RedirectResponse(url="/login?error=1", status_code=302)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=302)


@app.get("/auth/google")
async def google_login():
    """Redirect to Google OAuth consent screen"""
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "offline",
        "prompt": "consent"
    }
    auth_url = f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"
    return RedirectResponse(url=auth_url)


@app.get("/auth/callback")
async def google_callback(request: Request, code: str = None, error: str = None):
    """Handle Google OAuth callback"""
    if error:
        return RedirectResponse(url="/login?error=1", status_code=302)
    
    if not code:
        return RedirectResponse(url="/login?error=1", status_code=302)
    
    try:
        # Exchange authorization code for access token
        async with httpx.AsyncClient() as client:
            token_response = await client.post(GOOGLE_TOKEN_URL, data={
                "client_id": GOOGLE_CLIENT_ID,
                "client_secret": GOOGLE_CLIENT_SECRET,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": GOOGLE_REDIRECT_URI
            })
            
            if token_response.status_code != 200:
                return RedirectResponse(url="/login?error=1", status_code=302)
            
            token_data = token_response.json()
            access_token = token_data.get("access_token")
            
            if not access_token:
                return RedirectResponse(url="/login?error=1", status_code=302)
            
            # Get user info from Google
            user_response = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {access_token}"}
            )
            
            if user_response.status_code != 200:
                return RedirectResponse(url="/login?error=1", status_code=302)
            
            user_data = user_response.json()
            
            # Store user info in session
            request.session["user"] = {
                "email": user_data.get("email"),
                "name": user_data.get("name"),
                "picture": user_data.get("picture"),
                "provider": "google"
            }
            
            return RedirectResponse(url="/predict-page", status_code=302)
            
    except Exception as e:
        print(f"OAuth error: {e}")
        return RedirectResponse(url="/login?error=1", status_code=302)
