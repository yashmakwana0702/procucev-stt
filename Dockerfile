FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

# torch is pinned in requirements.txt; install it FIRST from PyTorch's own CUDA 12.1 wheel
# index (NVIDIA driver 525+ required; this GPU server's driver is far newer, so it's
# backward compatible). Then install everything else -- pip sees torch already satisfies
# the pin in requirements.txt and won't reinstall/overwrite it with a CPU-only build from
# plain PyPI. If the deploy host's driver is older than 525, switch this to cu118.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
RUN pip install --no-cache-dir -r requirements.txt

COPY alembic.ini .
COPY alembic ./alembic
COPY app ./app

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
