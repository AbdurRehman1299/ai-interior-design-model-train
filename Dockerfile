FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV PORT 7860

WORKDIR /app

# Install system dependencies required for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your app code
COPY app.py .

# --- IMPORTANT ---
# Ensure you have uploaded your trained "room_style.safetensors"
# to the Hugging Face Files tab. This copies it into the container.
COPY room_style.safetensors .

EXPOSE 7860

# We set a long timeout (300s) because image generation can be slow
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--timeout", "600", "app:app"]