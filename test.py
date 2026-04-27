import joblib
import numpy as np
import pandas as pd

pipe = joblib.load('fraud_pipeline.pkl')
df = pd.read_csv('creditcard.csv')

V_KEPT = [f'V{i}' for i in range(1, 29) if i not in (13, 15, 22, 24, 25, 26)]
FINAL_FEATURES = V_KEPT + ['amount_log1p', 'hour_sin', 'hour_cos']

# Подготовка
X = df.copy()
X['amount_log1p'] = np.log1p(X['Amount'])
hour = ((X['Time'] % 86400) / 3600).astype(int)
X['hour_sin'] = np.sin(2*np.pi*hour/24)
X['hour_cos'] = np.cos(2*np.pi*hour/24)
X_features = X[FINAL_FEATURES]

probs = pipe.predict_proba(X_features)[:, 1]

# Ищем ближайший к 0.20 (показывается LEGIT с probability ~20%)
target_legit = 0.20
idx_legit = np.argmin(np.abs(probs - target_legit))
print(f"=== LEGIT-LEANING EXAMPLE: probability = {probs[idx_legit]:.4f}, true class = {int(df.iloc[idx_legit]['Class'])} ===")
print("LEGIT_LEANING_EXAMPLE = {")
for v in V_KEPT:
    print(f'    "{v}": {df.iloc[idx_legit][v]:.4f},')
print(f'    "Amount": {df.iloc[idx_legit]["Amount"]:.2f},')
print(f'    "Time": {df.iloc[idx_legit]["Time"]:.1f},')
print("}\n")

# Ищем ближайший к 0.80 (показывается FRAUD с probability ~80%)
target_fraud = 0.80
idx_fraud = np.argmin(np.abs(probs - target_fraud))
print(f"=== FRAUD-LEANING EXAMPLE: probability = {probs[idx_fraud]:.4f}, true class = {int(df.iloc[idx_fraud]['Class'])} ===")
print("FRAUD_LEANING_EXAMPLE = {")
for v in V_KEPT:
    print(f'    "{v}": {df.iloc[idx_fraud][v]:.4f},')
print(f'    "Amount": {df.iloc[idx_fraud]["Amount"]:.2f},')
print(f'    "Time": {df.iloc[idx_fraud]["Time"]:.1f},')
print("}")