import pandas as pd
import requests
import time
import os
from dotenv import load_dotenv

load_dotenv()

API_URL = "http://127.0.0.1:8000/score"
API_KEY_NAME = os.getenv("API_KEY_NAME")
API_KEY_VALUE = os.getenv("API_KEY_VALUE")

HEADERS = {
    "Content-Type": "application/json", 
    API_KEY_NAME: API_KEY_VALUE
}

print("Cargando validacion...")
df_eval = pd.read_csv("data/raw/evaluation_sample.csv")

TOTAL_REQUESTS = 100
sample_data = df_eval.head(TOTAL_REQUESTS).to_dict(orient="records")

print(f"Iniciando simulacion de {TOTAL_REQUESTS} peticiones...")

resultados = []
errores = 0

for index, row in enumerate(sample_data):
    cleaned_row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
    payload = {
        "client_id": str(cleaned_row.get("client_id", f"UNKNOWN_{index}")),
        "data": cleaned_row,
    }

    try:
        response = requests.post(API_URL, headers=HEADERS, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            
            # --- DEBUG SALVAVIDAS ---
            if 'fraud_probability' not in result:
                print(f"[{index + 1}/5] LA API DEVOLVIO: {result}")
                break
            # -------------------------
            
            resultados.append(result['fraud_probability'])
            
            if index < 5:
                print(f"[{index + 1}/5] Cliente: {result.get('client_id')} | Fraude: {result.get('is_fraud_flag')} | Score: {result.get('fraud_probability', 0):.6f}")
        else:
            if index < 5:
                print(f"[{index + 1}/5] Error API: {response.text}")
            errores += 1
            
    except requests.exceptions.ConnectionError:
        print("Error de conexion con la API.")
        break

print("\n" + "="*40)
print("RESUMEN")
print("="*40)
if resultados:
    print(f"Total procesados con exito: {len(resultados)}")
    print(f"Errores 500: {errores}")
    print(f"Score Promedio: {sum(resultados)/len(resultados):.4f}")
    print(f"Score min: {min(resultados):.4f}")
    print(f"Score max: {max(resultados):.4f}")
    
    fraudes = sum(1 for score in resultados if score >= 0.28)
    print(f"Tasa de rechazo (Fraude > 0.28): {fraudes}/{len(resultados)} ({(fraudes/len(resultados))*100:.1f}%)")
print("="*40)