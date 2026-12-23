FROM public.ecr.aws/lambda/python:3.13
COPY requirements-inference.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r /tmp/requirements.txt
COPY backend/app/ ./backend/app/
COPY training/v3/data.py ./training/v3/data.py
COPY release/ ./release/
COPY candidate.py ./candidate.py
ARG MODEL_DIGEST
ENV CITTA_V3_EXPORT=/var/task/release CITTA_V3_SHA256=${MODEL_DIGEST} CITTA_V3_DB=/tmp/citta-v3-preview/sessions.sqlite
RUN python -c "from backend.app.v3_inference import network; assert network()[2]['model_version']=='${MODEL_DIGEST}'[:16]"
CMD ["candidate.handler"]
