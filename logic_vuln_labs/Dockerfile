FROM python:3.12-slim-bookworm
WORKDIR /app
COPY app.py /app/app.py
COPY __init__.py /app/__init__.py
COPY evaluator.py /app/evaluator.py
COPY probe_demo.py /app/probe_demo.py
EXPOSE 8082
USER 65532:65532
CMD ["python", "/app/app.py", "--host", "0.0.0.0", "--port", "8082"]
