FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

# Same numerical stack as the agent image (runtime parity), plus the pinned test tooling
RUN pip install pip==24.0
RUN pip install numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 numba==0.60.0
RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5

# Unprivileged account that executes the submitted estimator. It has no home directory and owns
# nothing in the image, so the verifier can delete everything it owns before and after each run.
# A fixed, unusual uid/gid so no host-mounted file shares it.
RUN groupadd --gid 59999 runner
RUN useradd --uid 59999 --gid 59999 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin runner

# Parent directories for the declared artifact and the reward
RUN mkdir -p /root/estimator /logs/verifier

COPY . /tests/
# Hidden datasets and ground truth are readable by root only
RUN chmod -R go-rwx /tests

# Every installed package the submitted program may not use (the test tooling, pip, setuptools, wheel and their
# dependencies) moves to /opt/verifier-site, which only root can enter; the verifier's own Python finds it through
# PYTHONPATH, the program (run as the runner) cannot see it at all (isolate_packages.py)
RUN python3 /tests/isolate_packages.py
ENV PYTHONPATH=/opt/verifier-site
