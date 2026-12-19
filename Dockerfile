FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

ADD https://huggingface.co/RayyanAhmed9477/house-price-prediction-model/resolve/main/house_price_model.pkl /app/house_price_model.pkl

COPY predict.py .

CMD ["python", "predict.py"]
