FROM python:3.10-slim

WORKDIR /app

# Dependencias del sistema para LightGBM y PostgreSQL
RUN apt-get update && apt-get install -y \
    libgomp1 \
    gcc \
    python3-dev \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos todo el proyecto
COPY . .

EXPOSE 8000

# Arrancamos la API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]