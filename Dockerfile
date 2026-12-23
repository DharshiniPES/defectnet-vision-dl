FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps -e .
RUN python -m defectnet.train

EXPOSE 8000
CMD ["uvicorn", "defectnet.api:app", "--host", "0.0.0.0", "--port", "8000"]
