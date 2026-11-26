FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY web ./web
COPY experiments/pg405_iva_experiment.py experiments/pg407_tcc_experiment.py experiments/pg408_dhp_experiment.py experiments/pg408_interactive_challenge.py ./experiments/
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
