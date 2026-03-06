from fastapi import FastAPI, HTTPException, Security, Depends, Request, BackgroundTasks
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import os
import sys
import redis.asyncio as redis
import json
import time
from contextlib import asynccontextmanager
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from api.models_db import Base, FraudEvaluation
from dotenv import load_dotenv
from src.features.FE import FeatureEngineeringPipeline

load_dotenv()

API_KEY_NAME = os.getenv("API_KEY_NAME")
API_KEY_VALUE = os.getenv("API_KEY_VALUE") 

DATABASE_URL = os.environ["DATABASE_URL"]
engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)

api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=True)

def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY_VALUE:
        raise HTTPException(status_code=403, detail="Acceso denegado: Token interno invalido")
    return api_key

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / 'models' / 'lgbm_fraud_model.joblib'
PIPELINE_PATH = BASE_DIR / 'models' / 'fe_pipeline_state.joblib'

try:
    print("Cargando modelo y pipeline desde:", MODEL_PATH, PIPELINE_PATH)
    model = joblib.load(MODEL_PATH)
    pipeline_state = joblib.load(PIPELINE_PATH)
    config = pipeline_state['config']
    
    if 'training_dtypes' not in pipeline_state:
        raise ValueError("El pipeline no tiene 'training_dtypes'")

    fe_pipeline = FeatureEngineeringPipeline()
    fe_pipeline.freq_maps = pipeline_state['freq_maps']
    fe_pipeline.agg_maps = pipeline_state['agg_maps']
    fe_pipeline.target_maps = pipeline_state['target_maps']
    fe_pipeline.iso_forest = pipeline_state['iso_forest']
    
    print("Modelo y pipeline cargados exitosamente")
except Exception as e:
    print(f"Error cargando los modelos: {e}")
    sys.exit(1)


REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield

app = FastAPI(
    title='Fraud Scoring API',
    description='Motor de Inferencia Async con Feature Store',
    version="1.0.0",
    lifespan=lifespan
)

class LoanRequest(BaseModel):
    client_id: str
    data: dict

async def get_db():
    async with AsyncSessionLocal() as db:
        yield db

@app.get("/health")
def health_check():
    return {"status": "ok", "model": "LightGBM Fraud Predictor"}


async def save_evaluation_to_db(db: AsyncSession, evaluation: FraudEvaluation):
    db.add(evaluation)
    await db.commit()


@app.post("/score", dependencies=[Depends(verify_api_key)])
async def score_fraud(request: LoanRequest, background_tasks: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    try:
        df_new = pd.DataFrame([request.data])
        
        for col in df_new.columns:
            if isinstance(df_new[col].iloc[0], (dict, list)):
                df_new[col] = str(df_new[col].iloc[0])


        
        # Regla A: Blacklist de Dominios de Email Temporales
        temp_domains = {'yopmail.com', 'tempmail.com', '10minutemail.com', 'guerrillamail.com', 'mailinator.com', 'throwawaymail.com'}
        if 'email' in df_new.columns:
            email_val = str(df_new['email'].iloc[0]).lower()
            domain = email_val.split('@')[1] if '@' in email_val else ''
            if domain in temp_domains:
                return {
                    "client_id": request.client_id,
                    "fraud_probability": 1.0,
                    "is_fraud_flag": True,
                    "risk_band": "Rejected (Hard Rule: Blacklisted Temp Email)",
                    "status": "success"
                }

        cached_history = await redis_client.get(f"client:{request.client_id}")
        history_data = json.loads(cached_history) if cached_history else {}

        # Regla B: Abuso de Dispositivo
        if history_data.get('device_repeat_count', 0) > 2:
            return {
                "client_id": request.client_id,
                "fraud_probability": 1.0,
                "is_fraud_flag": True,
                "risk_band": "Rejected (Hard Rule: Device Velocity Abuse)",
                "status": "success"
            }
            
        # Regla C: Historial de Default cronico
        if history_data.get('pay_max_days', -1) > 90:
            return {
                "client_id": request.client_id,
                "fraud_probability": 1.0,
                "is_fraud_flag": True,
                "risk_band": "Rejected (Hard Rule: Chronic Defaulter)",
                "status": "success"
            }



        if 'email' in df_new.columns:
            df_new['email_domain'] = df_new['email'].apply(lambda x: x.split('@')[1] if isinstance(x, str) and '@' in x else 'unknown')
        else:
            df_new['email_domain'] = 'unknown'

        if 'device_id' in df_new.columns and 'ip_address' in df_new.columns:
            df_new['uid_digital'] = df_new['device_id'].astype(str) + '_' + df_new['ip_address'].astype(str)
        else:
            df_new['uid_digital'] = 'unknown_unknown'

        # C. Ratios estáticos
        inc = pd.to_numeric(df_new.get('user_snapshot_gt_personal_monthly_household_income', 0), errors='coerce').fillna(0)
        exp = pd.to_numeric(df_new.get('user_snapshot_gt_personal_monthly_household_expenses', 0), errors='coerce').fillna(0)
        df_new['ratio_income_expenses'] = inc / (exp + 1)

        cols_snap = [c for c in df_new.columns if 'user_snapshot' in c]
        df_new['snapshot_null_count'] = df_new[cols_snap].isnull().sum(axis=1)




        redis_cols = [
            'payments_aggregated_avg_paid_in_days', 'pay_min_days', 'pay_max_days',
            'history_count', 'history_mean_amount', 'history_total_amount', 'history_std_amount',
            'hours_since_last_req_client_id', 'hours_since_last_req_device_id', 'hours_since_last_req_ip_address',
            'device_repeat_count', 'ip_repeat_count'
        ]
        
        if history_data:
            for c in redis_cols:
                df_new[c] = history_data.get(c, -1)
        else:
            for c in redis_cols:
                df_new[c] = -1


        if 'history_mean_amount' in df_new.columns:
            hist_amt = df_new['history_mean_amount'].replace(-1, np.nan)
            df_new['ratio_hist_amount_income'] = hist_amt / (inc + 1)
            df_new['ratio_hist_amount_income'] = df_new['ratio_hist_amount_income'].fillna(-1)
        else:
            df_new['ratio_hist_amount_income'] = -1

        df_new['city_domain_comb'] = df_new.get('city', pd.Series(['unknown'])).astype(str) + '_' + df_new['email_domain'].astype(str)


        if config.get('comb_pairs'):
            for col1, col2 in config['comb_pairs']:
                val1 = df_new.get(col1, pd.Series(['unknown']))
                val2 = df_new.get(col2, pd.Series(['unknown']))
                df_new[f"{col1}_{col2}_comb"] = val1.astype(str) + "_" + val2.astype(str)
        
        if config.get('freq_cols'):
            for col in config['freq_cols']:
                val = pipeline_state['freq_maps'].get(col, {})
                df_new[f'{col}_freq'] = df_new.get(col, pd.Series([''])).map(val).fillna(0)
                    
        if config.get('target_enc_cols'):
            for col in config['target_enc_cols']:
                tmap, gmean = pipeline_state['target_maps'].get(col, ({}, 0))
                df_new[f'{col}_target_enc'] = df_new.get(col, pd.Series([''])).map(tmap).fillna(gmean)

        if config.get('agg_groups'):
            for name, (group_col, agg_map) in pipeline_state['agg_maps'].items():
                df_new[name] = df_new.get(group_col, pd.Series([''])).map(agg_map).fillna(-1)

        if config.get('iso_cols'):
            cols_iso = [c for c in config['iso_cols'] if c in df_new.columns]
            if len(cols_iso) == len(config['iso_cols']):
                X_iso = df_new[cols_iso].fillna(0) 
                df_new['anomaly_score'] = -1 * pipeline_state['iso_forest'].decision_function(X_iso)
            else:
                df_new['anomaly_score'] = 0

        training_dtypes = pipeline_state['training_dtypes']
        expected_cols = training_dtypes.index.tolist()
        
        for col in expected_cols:
            if col not in df_new.columns:
                if training_dtypes[col].name == 'category' or training_dtypes[col].name == 'object':
                    df_new[col] = 'unknown'
                else:
                    df_new[col] = -1
                    
        df_new = df_new[expected_cols]
        df_new = df_new.astype(training_dtypes)
        
        fraud_probability = model.predict_proba(df_new)[0][1]
        optimal_threshold = 0.28 
        is_fraud_flag = bool(fraud_probability >= optimal_threshold)
        
        new_evaluation = FraudEvaluation(
            client_id=request.client_id,
            fraud_probability=float(fraud_probability),
            is_fraud_flag=is_fraud_flag,
            risk_band="High" if is_fraud_flag else "Low"
        )
        background_tasks.add_task(save_evaluation_to_db, db, new_evaluation)
        
        return {
            "client_id": request.client_id,
            "fraud_probability": float(fraud_probability),
            "is_fraud_flag": is_fraud_flag,
            "risk_band": "High" if is_fraud_flag else "Low",
            "status": "success"
        }

    except Exception as e:
        import traceback
        traceback.print_exc() 
        raise HTTPException(status_code=500, detail=str(e))
    
    
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    response.headers["X-Process-Time"] = str(duration)
    print(f"{request.method} {request.url} completed in {duration:.4f} seconds with status {response.status_code}")
    return response