FROM ghcr.io/astral-sh/uv:0.13.4 AS uv
FROM python:3.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY pyproject.toml uv.lock README.md ./
COPY src src
COPY configs configs
RUN uv sync --locked --no-dev --extra ml --extra rfdetr --extra evaluation --python /usr/local/bin/python
ENV PATH="/work/.venv/bin:$PATH"
ENV OCTOPATH_DETECTOR_EXTRAS="ml rfdetr evaluation"
ENTRYPOINT ["octopus"]
CMD ["doctor"]
