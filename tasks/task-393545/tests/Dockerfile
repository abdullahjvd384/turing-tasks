FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

# Same numerical stack as the agent image, plus the pinned test tooling
RUN pip install pip==24.0
RUN pip install numpy==1.26.4
RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5

# Unprivileged account that executes the submitted solver and the reference solver. It has no home
# directory and owns nothing in the image, so the verifier can delete everything it owns before and after
# each run. A fixed, unusual uid/gid so no host-mounted file shares it.
RUN groupadd --gid 59999 runner
RUN useradd --uid 59999 --gid 59999 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin runner

# Parent directories for the declared artifact and the reward
RUN mkdir -p /root/solver /logs/verifier

COPY . /tests/
# Additional problems files, the reference solver and the trusted problem modules: root only
RUN chmod -R go-rwx /tests
