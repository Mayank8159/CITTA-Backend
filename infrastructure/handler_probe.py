"""Probe the packaged handler from inside an isolated Linux container."""

import base64
import json
import os
import resource
import secrets
import time

started = time.perf_counter()
os.environ["CITTA_TOKENS"] = secrets.token_urlsafe(32)
os.environ["CITTA_DB"] = "/tmp/probe.sqlite"
os.environ.pop("CITTA_TABLE", None)


def run(handler):
    def call(method, path, data=None, auth=True, status=200):
        headers = {"host": "localhost", "content-type": "application/json"}
        if auth:
            headers["authorization"] = "Bearer " + os.environ["CITTA_TOKENS"]
        event = dict(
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
            body=json.dumps(data) if data is not None else "",
        )
        response = handler(event, None)
        if response["statusCode"] != status:
            raise RuntimeError(f"{method} {path} returned {response['statusCode']}")
        body = response["body"]
        if response.get("isBase64Encoded"):
            body = base64.b64decode(body)
        return json.loads(body) if body else None

    assert call("GET", "/health", auth=False)["ok"]
    ready = call("GET", "/ready", auth=False)
    assert ready["ready"] and ready["version"] == os.environ["EXPECTED_VERSION"]
    startup = time.perf_counter() - started
    call("GET", "/sessions", auth=False, status=401)
    sid = call("POST", "/sessions", {})["id"]
    other = call("POST", "/sessions", {})["id"]

    def chat(step, msg, session=sid):
        reply = call(
            "POST",
            "/chat",
            dict(session_id=session, message=msg, previous_state=dict(step=step)),
        )
        assert (
            reply["transition_id"] == step + 1
            and reply["model_version"] == ready["version"]
        )
        return reply

    assert chat(0, "Explain memory")["routing"]["intent"] == "memory"
    assert (
        chat(1, "No, I meant attention, not memory")["routing"]["intent"] == "attention"
    )
    assert chat(0, "What was our first topic?", other)["source"] == "clarification"
    for i in range(2, 30):
        assert chat(i, f"{i} + 3")["response"].endswith(" " + str(i + 3))
    assert chat(30, "What was our first topic?")["routing"]["intent"] == "memory"
    assert chat(31, "What was our second topic?")["routing"]["intent"] == "attention"
    assert len(call("GET", "/sessions/" + sid)["turns"]) == 24
    for i in range(32, 61):
        chat(i, "2 + 3")
    assert chat(61, "What was our first topic?")["source"] == "clarification"
    call("DELETE", "/memory")
    assert chat(62, "What was our first topic?")["source"] == "clarification"
    for session in (sid, other):
        call("DELETE", "/sessions/" + session)
    assert not call("GET", "/sessions")
    advanced = "conditional_trace" in call("GET", "/capabilities")["tools"]
    if ready.get("name") == "citta-medium-v15":
        probe = call("POST", "/sessions", {})["id"]
        first = chat(0, "I am nervous. Help me pack", probe)
        assert (
            first["routing"]["style"] == "gentle"
            and len(first["response_emotion"]) == 6
        )
        chat(1, "tell me more", probe)
        extra = chat(2, "another tip", probe)
        assert (
            extra["routing"]["style_source"] == "topic_followup"
            and extra["response"] != first["response"]
        )
        assert "बिहार" in chat(3, "नालंदा", probe)["response"]
        chat(4, "quiz me", probe)
        assert "सही जवाब" in chat(5, "Bihar", probe)["response"]
        call("DELETE", "/sessions/" + probe)
    if advanced:
        probe = call("POST", "/sessions", {})["id"]
        assert chat(0, "Solve 3x + 2 = 10", probe)["response"].endswith(" 8/3")
        assert chat(1, "multiply that by 6", probe)["response"].endswith(" 16")
        code = "Trace Python:\nx=4\nif x > 2: print(x * 2)"
        assert chat(2, code, probe)["response"].endswith("Output\n8")
        assert chat(3, "Explain variables and loops", probe)["routing"]["choices"] == [
            "variable",
            "loop",
        ]
        assert chat(4, "The second one", probe)["subject"] == "loop"
        call("DELETE", "/sessions/" + probe)
        assert not call("GET", "/sessions")
    print(
        json.dumps(
            dict(
                version=ready["version"],
                profile=ready["config"]["profile"],
                startup_to_ready_s=round(startup, 3),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                turns=63,
                advanced_checks=5 if advanced else 0,
                expired=True,
                isolated=True,
                cleared=True,
            )
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the probe with assertions enabled")
    from backend.app.lambda_handler import handler

    run(handler)
