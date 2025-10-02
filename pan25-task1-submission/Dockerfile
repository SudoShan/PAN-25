FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y git wget && rm -rf /var/lib/apt/lists/*

# Create workdir
WORKDIR /workspace

# Copy files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY run.py .
COPY model/ ./model/

# Default command
ENTRYPOINT ["python", "run.py"]
