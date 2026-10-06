FROM python:3.11-slim

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip==24.0 && \
    python -m pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

WORKDIR /root

# Development datasets (no ground truth is shipped)
COPY data /root/data

# Location of the deliverable; must start empty
RUN mkdir -p /root/estimator
