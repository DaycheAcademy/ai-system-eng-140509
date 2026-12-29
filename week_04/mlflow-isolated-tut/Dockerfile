FROM python:3.13-slim
RUN pip install --no-cache-dir "mlflow==3.6.0" "sqlalchemy==2.0.59"
WORKDIR /tracking
RUN useradd --uid 10001 --create-home app && chown app:app /tracking
USER app
EXPOSE 5000
CMD ["mlflow","server","--host","0.0.0.0","--port","5000","--backend-store-uri","sqlite:////tracking/mlflow.db","--artifacts-destination","/tracking/artifacts","--allowed-hosts","localhost:*,127.0.0.1:*"]
