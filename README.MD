# Real-Time Credit Fraud Detection Engine (MLOps & Data Science)

Este repositorio contiene un sistema End-to-End para la detección de fraude en solicitudes de crédito. El proyecto abarca desde el Análisis Exploratorio de Datos (EDA) y entrenamiento de modelos, .hasta el despliegue en producción mediante una arquitectura basada en contenedores con un Feature Store en tiempo real.

## Arquitectura del Sistema

El sistema está diseñado para operar con baja latencia en entornos productivos, separando la lógica de Data Science del entorno de inferencia (Servicio Online).

- **Motor de Inferencia (FastAPI)**: API RESTful asincrónica que recibe solicitudes, filtra mediante Hard Rules Zero-Trust, ejecuta el modelo y utiliza Background Tasks para escritura en base de datos sin impacto en la latencia. Incluye Middleware para monitoreo de tiempos de respuesta.
- **Feature Store (Redis)**: Base de datos en memoria (Key-Value) que almacena el historial de pagos y métricas de Device Fingerprinting pre-calculadas para proveer contexto al modelo en milisegundos.
- **Base de Datos Operativa (PostgreSQL)**: Almacenamiento transaccional de cada evaluación realizada (score, flag de fraude, metadata) para futuro reentrenamiento y monitoreo.
- **Orquestación (Docker)**: Todo el entorno de inferencia está contenerizado y manejado vía docker-compose.
- **Model Tracking (MLflow)**: Servidor de tracking integrado en la flota de contenedores para gestionar el ciclo de vida del modelo, versionado y registro de experimentos.

## Estructura del Proyecto

```
├── api/ 
│   ├── main.py                # Endpoint de FastAPI y lógica de inferencia
│   └── models_db.py           # Esquemas de SQLAlchemy para PostgreSQL
│
├── data/ 
│   ├── raw/                   # Datasets originales (ignorados en git)
│   └── processed/             # Datos limpios y procesados (ignorados en git)
│
├── notebooks/ 
│   ├── 01_EDA.ipynb           # Análisis exploratorio y limpieza
│   ├── 02_Feature_Engineering_Dev.ipynb # Entrenamiento, validación y Feature Engineering
│   └── 03_Final_Pipeline_Delivery.ipynb # Exportación del pipeline y esquema de tipos (Joblib)
│
├── src/ 
│   ├── features/ 
│   │   └── FE.py              # Pipeline de Feature Engineering (usado en training e inferencia)
│   └── models/ 
│       └── trainer.py         # Clase para entrenamiento, validación y CV
│
├── docs/                      # Resúmenes ejecutivos y presentaciones
├── docker-compose.yml         # Orquestación de contenedores (API, Redis, Postgres)
├── Dockerfile                 # Imagen de la API
├── sync_redis.py              # Script de ingesta batch para el Feature Store
├── simulator.py               # Simulador de tráfico para pruebas de carga
└── requirements.txt           # Dependencias
```

## Metodología de Data Science

- **Validación Temporal**: Se utilizó un esquema Time Series Split para simular un entorno productivo real y evitar data leakage.
- **Robustez**: Se aplicaron pruebas de Adversarial Validation y tests de sensibilidad a identificadores ("Amnesia Test") para asegurar que el modelo detecte patrones de comportamiento y no solo memorice identidades.
- **Modelo**: El núcleo predictivo es un LightGBM optimizado para maximizar la precisión en el top 2% de la población de mayor riesgo, alineado con políticas de negocio estrictas.
- **Online-Offline Skew Mitigation**: El pipeline de Feature Engineering exporta el esquema estricto de tipos de Pandas (dtypes) durante el entrenamiento para forzar la misma estructura durante la inferencia en tiempo real.

## Instrucciones de Ejecución (Inferencia Local)

Para levantar la infraestructura de microservicios en tu máquina:

1. **Levantar los servicios (API, Postgres, Redis)**:

   ```bash
   docker-compose up -d --build
   ```

2. **Poblar el Feature Store**:
   
   Ejecutar el script de ingesta para pre-calcular los historiales y subirlos a Redis:

   ```bash
   python sync_redis.py
   ```

3. **Simular tráfico**:
   
   Disparar peticiones JSON concurrentes a la API para verificar la latencia y los scores:

   ```bash
   python simulator.py
   ```