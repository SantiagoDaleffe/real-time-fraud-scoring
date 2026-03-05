import pandas as pd
import redis
import json

print("Conectando al Feature Store (Redis)...")
r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)

print("Calculando historial de pagos...")
payments = pd.read_csv('data/raw/payments.csv')
payments['created_at'] = pd.to_datetime(payments['created_at'])
payments['created_loan'] = pd.to_datetime(payments['created_loan'])

mask_ok = payments['status'] == 'approved'
payments.loc[mask_ok, 'days_to_pay'] = (payments.loc[mask_ok, 'created_at'] - payments.loc[mask_ok, 'created_loan']).dt.days

pay_features = payments[mask_ok].groupby('user_id').agg({
    'days_to_pay': ['mean', 'min', 'max'],
    'amount': ['count', 'mean', 'sum', 'std']
})
pay_features.columns = [
    'payments_aggregated_avg_paid_in_days', 'pay_min_days', 'pay_max_days',
    'history_count', 'history_mean_amount', 'history_total_amount', 'history_std_amount'
]
pay_features = pay_features.fillna(-1).reset_index()

print("Calculando Device Fingerprinting y Velocidad...")
df_dev = pd.read_csv('data/processed/dev_clean_base.csv')
df_eval = pd.read_csv('data/raw/evaluation_sample.csv')




df_full = pd.concat([df_dev, df_eval], ignore_index=True)
df_full['application_date'] = pd.to_datetime(df_full['application_date'])
df_full = df_full.sort_values('application_date')

df_full['device_repeat_count'] = df_full.groupby('device_id').cumcount() + 1
df_full['ip_repeat_count'] = df_full.groupby('ip_address').cumcount() + 1

for col in ['device_id', 'ip_address', 'client_id']:
    df_full[f'prev_date_{col}'] = df_full.groupby(col)['application_date'].shift(1)
    df_full[f'hours_since_last_req_{col}'] = (df_full['application_date'] - df_full[f'prev_date_{col}']).dt.total_seconds() / 3600

cols_vel = [c for c in df_full.columns if 'hours_since' in c or 'repeat_count' in c]
df_full[cols_vel] = df_full[cols_vel].fillna(-1)


df_redis = df_eval[['client_id']].merge(df_full[['client_id'] + cols_vel].drop_duplicates('client_id', keep='last'), on='client_id', how='left')
df_redis = df_redis.merge(pay_features, left_on='client_id', right_on='user_id', how='left')


print("Limpiando llaves viejas y subiendo paquete al Feature Store...")
r.flushdb() 
records = df_redis.to_dict(orient='records')

for row in records:
    client_id_clean = str(row['client_id'])
    row.pop('client_id', None)
    row.pop('user_id', None)
    clean_dict = {k: (-1 if pd.isna(v) else v) for k, v in row.items()}
    r.set(f"client:{client_id_clean}", json.dumps(clean_dict))

print("Proceso de sincronizacion con Redis completado")