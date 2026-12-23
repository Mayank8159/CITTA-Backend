"""Local Lambda emulator only. Fail closed if accidentally shipped to AWS."""

import os

import torch
from mangum import Mangum

from backend.app.v3_api import app

if os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
    raise RuntimeError(
        "V3 release blocked pending persistent session storage and production review"
    )
torch.set_num_threads(1)
handler = Mangum(app, lifespan="off")
