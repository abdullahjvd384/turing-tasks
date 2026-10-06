FROM python:3.11-slim

# Same numerical stack as the agent image (runtime parity), plus the pinned test tooling
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip==24.0 && \
    python -m pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

# Unprivileged account that executes the submitted estimator
RUN useradd --create-home --shell /usr/sbin/nologin runner

# Parent directories for the declared artifact and the reward
RUN mkdir -p /root/estimator /logs/verifier

COPY . /tests/
# Hidden datasets and ground truth are readable by root only
RUN chmod -R go-rwx /tests
