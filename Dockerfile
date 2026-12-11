FROM docker:27-cli AS docker-cli

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Static Docker CLI binary so the API container can spawn isolated sibling test sandboxes
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt \
    && groupadd --gid 10001 codedesk \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin codedesk

COPY app /app/app
COPY examples /app/examples
COPY client.py /app/client.py

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
