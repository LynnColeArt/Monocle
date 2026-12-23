FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
# Compose runs without a GPU. Avoid pulling the CUDA runtime into the image.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    'torch==2.16.0+cpu' 'torchvision==0.29.2+cpu' -r requirements.txt

# Pre-download the model to avoid runtime delay
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY app.py ./

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
