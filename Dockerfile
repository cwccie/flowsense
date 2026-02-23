FROM python:3.11-slim AS base

LABEL maintainer="Corey Wade <corey@cwccie.com>"
LABEL description="FlowSense: GNN-based NetFlow anomaly detector"

WORKDIR /app

RUN groupadd -r flowsense && useradd -r -g flowsense flowsense

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

RUN pip install --no-cache-dir .

USER flowsense

ENTRYPOINT ["flowsense"]
CMD ["--help"]
