import os
import joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH = os.environ.get("FLIGHT_DATA_PATH", os.path.join("storage", "app", "data", "Clean_Dataset.csv"))
ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", os.path.join("ml", "artifacts"))
MODEL_PATH = os.path.join(ARTIFACT_DIR, "model.joblib")
PREPROCESSOR_PATH = os.path.join(ARTIFACT_DIR, "preprocessor.joblib")

os.makedirs(ARTIFACT_DIR, exist_ok=True)


def normalize_stops(value: str) -> int:
	if pd.isna(value):
		return 0
	value = str(value).strip().lower()
	mapping = {
		"zero": 0,
		"non-stop": 0,
		"nonstop": 0,
		"one": 1,
		"1": 1,
		"two": 2,
		"2": 2,
	}
	return mapping.get(value, 2)


def duration_to_minutes(value) -> float:
	try:
		return float(value) * 60.0
	except Exception:
		return np.nan


def load_data(path: str) -> pd.DataFrame:
	print(f"Loading data from {path}")
	print("Looking for dataset at:", os.path.abspath(path))
	df = pd.read_csv(path)
	# Drop unnamed index column if present
	for col in list(df.columns):
		if col.lower().startswith("unnamed") or col == "":
			df = df.drop(columns=[col])
			break
	# Standardize column names
	df.columns = [c.strip().lower() for c in df.columns]
	# Required columns
	required = [
		"airline","source_city","departure_time","stops","destination_city","class","duration","days_left","price"
	]
	missing = [c for c in required if c not in df.columns]
	if missing:
		raise ValueError(f"Missing required columns: {missing}")
	return df


def build_pipeline(categorical_features, numeric_features):
	categorical_transformer = OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=True)
	preprocessor = ColumnTransformer(
		transformers=[
			("cat", categorical_transformer, categorical_features),
			("num", "passthrough", numeric_features),
		],
		remainder="drop",
	)
	model = RandomForestRegressor(
		n_estimators=300,
		random_state=42,
		n_jobs=-1,
		max_depth=None,
	)
	pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
	return pipe


def main():
	df = load_data(DATA_PATH)
	# Clean fields
	df["stops"] = df["stops"].apply(normalize_stops).astype(int)
	df["duration_min"] = df["duration"].apply(duration_to_minutes)
	df["days_left"] = pd.to_numeric(df["days_left"], errors="coerce")
	# Drop rows with missing target or essential features
	df = df.dropna(subset=["price","duration_min","days_left"]).copy()
	X = df[["airline","source_city","destination_city","class","departure_time","stops","duration_min","days_left"]]
	y = pd.to_numeric(df["price"], errors="coerce")
	mask = y.notna()
	X, y = X[mask], y[mask]

	categorical_features = ["airline","source_city","destination_city","class","departure_time"]
	numeric_features = ["stops","duration_min","days_left"]

	pipe = build_pipeline(categorical_features, numeric_features)
	print("Training model...")
	pipe.fit(X, y)

	# In-sample evaluation (quick sanity check)
	preds = pipe.predict(X)
	mae = mean_absolute_error(y, preds)
	rmse = mean_squared_error(y, preds, squared=False)
	print({"mae": mae, "rmse": rmse})

	# Persist artifacts
	joblib.dump(pipe, MODEL_PATH)
	print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
	main()
