from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()

class FraudEvaluation(Base):
    __tablename__ = "fraud_evaluations"

    id = Column(Integer, primary_key=True, index=True)
    client_id = Column(String, index=True)
    fraud_probability = Column(Float)
    is_fraud_flag = Column(Boolean)
    risk_band = Column(String)
    evaluated_at = Column(DateTime, default=datetime.utcnow)