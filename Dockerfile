FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
# Trained artefacts are produced by `make all` and mounted or copied in:
#   model_multilingual.pt, ltr_full.txt, lexical_stats_{us,es,jp}.npz
COPY artifacts/model_multilingual.pt artifacts/ltr_full.txt artifacts/lexical_stats_*.npz ./artifacts/

EXPOSE 8000
CMD ["uvicorn", "prodsearch.serve:app", "--host", "0.0.0.0", "--port", "8000"]
