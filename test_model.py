import joblib
import numpy as np

model = joblib.load("model_risiko_v1.joblib")
scaler = joblib.load("scaler_risiko_v1.joblib")

data = np.array([[85,7]])

data_scaled = scaler.transform(data)

hasil = model.predict(data_scaled)

print("Hasil Prediksi :", hasil[0])