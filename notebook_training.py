import os
import pandas as pd
import joblib
import boto3
from dotenv import load_dotenv

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

load_dotenv()

s3 = boto3.client(
    "s3",
    endpoint_url=os.getenv("DO_SPACES_ENDPOINT"),
    aws_access_key_id=os.getenv("DO_SPACES_KEY"),
    aws_secret_access_key=os.getenv("DO_SPACES_SECRET"),
    region_name=os.getenv("DO_SPACES_REGION"),
)

BUCKET = os.getenv("DO_SPACES_BUCKET")

os.makedirs("tmp_data", exist_ok=True)

s3.download_file(BUCKET, "data/halfmarathon_wroclaw_2023__final.csv", "tmp_data/2023.csv")
s3.download_file(BUCKET, "data/halfmarathon_wroclaw_2024__final.csv", "tmp_data/2024.csv")

df = pd.concat([pd.read_csv("tmp_data/2023.csv"), pd.read_csv("tmp_data/2024.csv")], ignore_index=True)
df.head()

df.columns

COL_AGE = "age"
COL_GENDER = "gender"
COL_5K = "time_5k_sec"
COL_TARGET = "halfmarathon_time_sec"

df = df.dropna(subset=[COL_AGE, COL_GENDER, COL_5K, COL_TARGET])

X = df[[COL_AGE, COL_GENDER, COL_5K]]
y = df[COL_TARGET]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", [COL_AGE, COL_5K]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [COL_GENDER]),
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("MAE [sec]:", mean_absolute_error(y_test, pred))

joblib.dump(model, "model.joblib")
print("✅ zapisano model.joblib")

s3.upload_file("model.joblib", BUCKET, "models/halfmarathon/latest/model.joblib")
print("✅ model wysłany do Spaces")
