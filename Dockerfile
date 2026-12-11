FROM python:3.12.13-slim
COPY requirements.txt pyproject.toml README.md NOTICE study/
COPY design study/design
COPY code study/code
RUN python -m pip install --no-cache-dir ./study
CMD ["tessera-study", "--help"]
