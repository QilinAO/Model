FROM python:3.11-slim

# ติดตั้ง system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# ติดตั้ง Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# สร้างโฟลเดอร์ models และ copy โมเดล
RUN mkdir -p /app/models
COPY models/best/ /app/models/best/
COPY models/class_to_idx.json /app/models/
COPY models/taxonomy_map.json /app/models/

EXPOSE 8000

# รัน FastAPI application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
