#!/bin/bash

PORT=${PORT:-8501}

exec streamlit run app.py \
  --server.headless true \
  --server.address 0.0.0.0 \
  --server.port $PORT
