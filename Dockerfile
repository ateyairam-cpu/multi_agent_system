FROM python:3.10-slim

WORKDIR /app
COPY multi_agent_system.py /app/multi_agent_system.py

RUN pip install --no-cache-dir --upgrade pip

CMD ["python", "multi_agent_system.py"]
