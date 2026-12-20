FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 非 root 用户（uid 1000，与宿主机普通用户一致，方便写挂载目录）
RUN groupadd --gid 1000 appuser \
 && useradd --uid 1000 --gid 1000 --create-home appuser

# 先装 CPU 版 torch，避免拉 2GB+ CUDA wheel
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# 模型缓存目录提前建好并授权，named volume 首次挂载会继承该属主
RUN mkdir -p /models && chown -R appuser:appuser /app /models

COPY --chown=appuser:appuser . .

USER appuser

ENV HF_HOME=/models

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]