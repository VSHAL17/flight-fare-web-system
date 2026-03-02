## ML service (training + API)

### 1) Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
pip install -r ml/requirements.txt
```

### 2) Train the model

```powershell
# Uses storage/app/data/Clean_Dataset.csv by default
python ml/train.py
```
Artifacts will be saved to `ml/artifacts/model.joblib`.

### 3) Run the FastAPI service

```powershell
uvicorn ml.service:app --reload --host 127.0.0.1 --port 8001
```

### 4) Test the API

```powershell
curl -X POST http://127.0.0.1:8001/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"airline\":\"Vistara\",\"source_city\":\"Delhi\",\"destination_city\":\"Mumbai\",\"clazz\":\"Economy\",\"departure_time\":\"Morning\",\"stops\":0,\"duration_min\":130,\"days_left\":5}"
```

### Notes
- Dataset path can be overridden: `set FLIGHT_DATA_PATH=full\path\to\file.csv`
- Ensure your dataset columns match those used in `ml/train.py`.
