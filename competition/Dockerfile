# Provisional contract container; validate against organiser's actual harness.
FROM python:3.12-slim
WORKDIR /app
COPY diagnosis_system.py .
USER 65534:65534
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python","-c","import diagnosis_system; diagnosis_system.DiagnosisSystem()"]
