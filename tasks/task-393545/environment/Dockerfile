FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

RUN pip install pip==24.0
RUN pip install numpy==1.26.4

WORKDIR /root

# Fixed problem definition (geometry, coefficient field, boundary conditions, sources): read-only
COPY problem /root/problem
RUN chmod 0444 /root/problem/geom3d.py /root/problem/beta_field3d.py
RUN chmod 0555 /root/problem

# Starting-point solver; /root/solver is the collected deliverable
COPY solver /root/solver

# Development problems file
COPY data /root/data

# /root/solver is collected as the task artifact. Keep compiled caches out of it: no Python bytecode
# (__pycache__/*.pyc) is written, and any Numba cache would go to /tmp.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPYCACHEPREFIX=/tmp/pycache
ENV NUMBA_CACHE_DIR=/tmp/numba_cache
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
