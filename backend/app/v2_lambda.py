"""Separate on-demand Lambda handler. No model or network work at import."""

from mangum import Mangum

from .v2_api import app

handler = Mangum(app, lifespan="off")
