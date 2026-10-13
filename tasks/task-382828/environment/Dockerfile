FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip==24.0 && \
    python -m pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

WORKDIR /root

# Development gauge records (no ground truth is shipped)
COPY data /root/data

# Location of the deliverable; must start empty
RUN mkdir -p /root/estimator
