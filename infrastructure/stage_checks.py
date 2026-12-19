"""Exercise the private staging handler using synthetic API Gateway events."""

import base64
import json
import re
from time import perf_counter


def require(value, message):
    if not value:
        raise RuntimeError(message)


def report_metrics(log):
    report = next(
        (line for line in reversed(log.splitlines()) if line.startswith("REPORT ")), ""
    )
    metrics = {}
    for label, key in (
        ("Duration", "duration_ms"),
        ("Billed Duration", "billed_ms"),
        ("Max Memory Used", "peak_mb"),
        ("Init Duration", "init_ms"),
    ):
        match = re.search(r"(?:^|\s)" + label + r":\s*([\d.]+)", report)
        if match:
            metrics[key] = float(match[1])
    return metrics


def event(method, path, token=None, body=None):
    headers = {
        "content-type": "application/json",
        "host": "stage.invalid",
        "origin": "https://citta-rose.vercel.app",
    }
    if token:
        headers["authorization"] = "Bearer " + token
    return dict(
        version="2.0",
        routeKey="$default",
        rawPath=path,
        rawQueryString="",
        headers=headers,
        requestContext=dict(
            http=dict(
                method=method, path=path, sourceIp="127.0.0.1", protocol="HTTP/1.1"
            )
        ),
        isBase64Encoded=False,
        body=json.dumps(body) if body is not None else "",
    )


class Probe:
    def __init__(self, client, function, token, version):
        self.client = client
        self.function = function
        self.token = token
        self.version = version
        self.metrics = []

    def call(self, method, path, body=None, *, auth=True, status=200, label=None):
        payload = event(method, path, self.token if auth else None, body)
        start = perf_counter()
        result = self.client.invoke(
            FunctionName=self.function,
            Qualifier="candidate",
            InvocationType="RequestResponse",
            LogType="Tail",
            Payload=json.dumps(payload).encode(),
        )
        data = json.loads(result["Payload"].read())
        row = dict(
            check=label or method + " " + path.split("/")[1],
            elapsed_ms=round((perf_counter() - start) * 1000, 2),
            version=result["ExecutedVersion"],
        )
        row.update(
            report_metrics(
                base64.b64decode(result["LogResult"]).decode("utf8", errors="replace")
            )
        )
        self.metrics.append(row)
        require(not result.get("FunctionError"), "Lambda invocation failed")
        require(
            data["statusCode"] == status,
            f"Expected {status} on {method} {path.split('/')[1]}, got {data['statusCode']}",
        )
        if path == "/ready":
            require(
                {k.lower(): v for k, v in data["headers"].items()}.get(
                    "access-control-allow-origin"
                )
                == payload["headers"]["origin"],
                "CORS mismatch",
            )
        raw = data["body"]
        return (
            json.loads(base64.b64decode(raw) if data.get("isBase64Encoded") else raw)
            if raw
            else None
        )

    def ready(self, label):
        data = self.call("GET", "/ready", auth=False, label=label)
        require(
            data["ready"]
            and data["version"] == self.version
            and data["config"]["profile"] == "small",
            "Unexpected staging model",
        )

    def exercise(self):
        self.ready("first_ready")
        require(self.call("GET", "/health", auth=False)["ok"], "Health failed")
        self.call(
            "GET", "/sessions", auth=False, status=401, label="anonymous_rejected"
        )
        a = self.call("POST", "/sessions", {})["id"]
        b = self.call("POST", "/sessions", {})["id"]
        try:

            def chat(sid, step, message, variant=0):
                reply = self.call(
                    "POST",
                    "/chat/regenerate" if variant else "/chat",
                    dict(
                        session_id=sid,
                        message=message,
                        previous_state={"step": step},
                        variant=variant,
                    ),
                    label="regenerate"
                    if variant
                    else f"turn_{step + 1}"
                    if sid == a
                    else "isolation",
                )
                require(
                    reply["transition_id"] == step + 1
                    and reply["model_version"] == self.version,
                    "State or version mismatch",
                )
                return reply

            first = chat(a, 0, "Explain memory")
            require(
                first["source"] == "decoder" and first["routing"]["intent"] == "memory",
                "Opening failed",
            )
            self.call(
                "POST",
                "/chat",
                dict(session_id=a, message="stale request", previous_state={"step": 0}),
                status=409,
                label="stale_step_rejected",
            )
            require(
                chat(a, 1, "No, I meant attention, not memory.")["routing"]["intent"]
                == "attention",
                "Correction failed",
            )
            require(
                chat(b, 0, "What was our first topic?")["source"] == "clarification",
                "Session leak",
            )
            require(
                chat(a, 2, "Give me a practical example")["source"] == "decoder",
                "Follow-up failed",
            )
            require(
                chat(a, 3, "Start with 12, add 3, then multiply by 2")[
                    "response"
                ].endswith(" 30"),
                "Arithmetic failed",
            )
            msg = "Divide that by 4"
            prev = chat(a, 4, msg)
            retry = chat(a, 4, msg, 1)
            require(
                retry["response"].endswith(" 15/2")
                and prev["response_id"] != retry["response_id"],
                "Regeneration failed",
            )
            rate = self.call(
                "POST",
                "/feedback",
                dict(session_id=a, response_id=retry["response_id"], rating="up"),
            )
            require(rate["rating"] == "up", "Feedback failed")
            for step in range(5, 11):
                require(
                    chat(a, step, f"{step} + 7")["response"].endswith(
                        " " + str(step + 7)
                    ),
                    "Tool failed",
                )
            require(
                chat(a, 11, "What was our first topic?")["routing"]["intent"]
                == "memory",
                "Recall failed",
            )
            require(
                len(self.call("GET", "/sessions/" + a)["turns"]) == 12,
                "Session persistence failed",
            )
        finally:
            for sid in (a, b):
                self.call("DELETE", "/sessions/" + sid)
        require(
            not self.call("GET", "/sessions")
            and not self.call("GET", "/feedback")
            and not self.call("GET", "/memory"),
            "Session cleanup failed",
        )
