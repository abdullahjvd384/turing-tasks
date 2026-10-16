FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

# Same numerical stack as the agent image (runtime parity), plus the pinned test tooling
RUN pip install pip==24.0
RUN pip install numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 numba==0.60.0
RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5

# Unprivileged account that executes the submitted estimator
RUN useradd --create-home --shell /usr/sbin/nologin runner

# Parent directories for the declared artifact and the reward
RUN mkdir -p /root/estimator /logs/verifier

COPY . /tests/
# Hidden literatures and ground truth are readable by root only
RUN chmod -R go-rwx /tests
