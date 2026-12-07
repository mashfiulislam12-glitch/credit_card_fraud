FROM python:3.13

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r requirements.txt

# FastAPI defaults to port 8000 instead of Streamlit's 8501
EXPOSE 8000

# Run FastAPI using uvicorn; 0.0.0.0 makes it accessible outside the container
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]


