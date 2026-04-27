import joblib, pandas as pd, numpy as np

pipe = joblib.load('fraud_pipeline.pkl')
df = pd.read_csv('creditcard.csv')

V_KEPT = [f'V{i}' for i in range(1, 29) if i not in (13, 15, 22, 24, 25, 26)]

# Лучший fraud
fraud_df = df[df['Class'] == 1].copy()
fraud_df['amount_log1p'] = np.log1p(fraud_df['Amount'])
hour = ((fraud_df['Time'] % 86400) / 3600).astype(int)
fraud_df['hour_sin'] = np.sin(2*np.pi*hour/24)
fraud_df['hour_cos'] = np.cos(2*np.pi*hour/24)
X_fraud = fraud_df[V_KEPT + ['amount_log1p', 'hour_sin', 'hour_cos']]
fraud_probs = pipe.predict_proba(X_fraud)[:, 1]
best_idx = fraud_probs.argmax()
print(f"=== FRAUD (prob={fraud_probs[best_idx]:.6f}) ===")
print("FRAUD_EXAMPLE = {")
for v in V_KEPT:
    print(f'    "{v}": {fraud_df.iloc[best_idx][v]:.4f},')
print(f'    "Amount": {fraud_df.iloc[best_idx]["Amount"]:.2f},')
print(f'    "Time": {fraud_df.iloc[best_idx]["Time"]:.1f},')
print("}")

# Типичный legit
legit_df = df[df['Class'] == 0].sample(5000, random_state=42).copy()
legit_df['amount_log1p'] = np.log1p(legit_df['Amount'])
hour = ((legit_df['Time'] % 86400) / 3600).astype(int)
legit_df['hour_sin'] = np.sin(2*np.pi*hour/24)
legit_df['hour_cos'] = np.cos(2*np.pi*hour/24)
X_legit = legit_df[V_KEPT + ['amount_log1p', 'hour_sin', 'hour_cos']]
legit_probs = pipe.predict_proba(X_legit)[:, 1]
median_idx = np.argsort(legit_probs)[len(legit_probs)//2]
print(f"\n=== LEGIT (prob={legit_probs[median_idx]:.6f}) ===")
print("LEGIT_EXAMPLE = {")
for v in V_KEPT:
    print(f'    "{v}": {legit_df.iloc[median_idx][v]:.4f},')
print(f'    "Amount": {legit_df.iloc[median_idx]["Amount"]:.2f},')
print(f'    "Time": {legit_df.iloc[median_idx]["Time"]:.1f},')
print("}")