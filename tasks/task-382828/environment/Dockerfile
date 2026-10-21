FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

RUN pip install pip==24.0
RUN pip install numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 numba==0.60.0

WORKDIR /root

# Development report files (no ground truth is shipped)
COPY data /root/data

# Location of the deliverable; must start empty
RUN mkdir -p /root/estimator

# /root/estimator is collected as the task artifact. Keep compiled caches out of it: no Python
# bytecode (__pycache__/*.pyc) is written, and Numba's on-disk cache goes to /tmp instead of
# /root/estimator/__pycache__.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPYCACHEPREFIX=/tmp/pycache
ENV NUMBA_CACHE_DIR=/tmp/numba_cache
