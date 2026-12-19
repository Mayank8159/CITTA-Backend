import base64
import io
import json

from backend.app import inference
from backend.app.lambda_handler import handler
from backend.app.main import app
from infrastructure.stage_checks import Probe, report_metrics


class LocalLambda:
    def invoke(self, **request):
        result = handler(json.loads(request["Payload"]), None)
        return dict(
            Payload=io.BytesIO(json.dumps(result).encode()),
            ExecutedVersion="1",
            LogResult=base64.b64encode(
                b"REPORT RequestId: fake Duration: 3.4 ms Billed Duration: 4 ms Max Memory Used: 399 MB"
            ),
        )


def test_metrics():
    assert report_metrics(
        "REPORT RequestId: fake Duration: 8 ms Billed Duration: 9 ms Init Duration: 340.25 ms"
    ) == {"duration_ms": 8, "billed_ms": 9, "init_ms": 340.25}
    assert report_metrics("log without report") == {}


def test_staging_contract(tmp_path, monkeypatch):
    model, _, meta = inference.load()
    if not model.router or meta["config"]["profile"] != "small":
        import pytest

        pytest.skip("Run with CITTA_MODEL set to the routed Small staging candidate")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "stage.sqlite"))
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    monkeypatch.setenv("CITTA_TOKENS", "local-stage")
    # The application reads CORS settings when its module is imported.
    monkeypatch.setattr(app, "middleware_stack", None)
    monkeypatch.setitem(
        app.user_middleware[0].kwargs,
        "allow_origins",
        ["https://citta-rose.vercel.app"],
    )
    probe = Probe(LocalLambda(), "local", "local-stage", meta["version"])
    probe.exercise()
    assert len(probe.metrics) < 40
