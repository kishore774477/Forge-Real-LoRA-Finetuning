from fastapi.testclient import TestClient

from forge.server import create_app

client = TestClient(create_app())


def test_root_redirects_to_dashboard():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/web/index.html"
    assert client.get("/web/index.html").status_code == 200


def test_meta():
    m = client.get("/api/meta").json()
    assert m["base_params"] > 10000
    assert m["knowledge_probe"]["accuracy"] >= 0.8
    assert len(m["held_examples"]) == 17


def test_reset_step_eval_compare_and_lora_check():
    s = client.post("/api/reset", json={"mode": "lora", "r": 2, "targets": "attention"}).json()
    assert s["summary"]["trainable_params"] == 2 * 4 * 2 * 96
    s = client.post("/api/step", json={"n": 10}).json()
    assert s["summary"]["steps"] == 10 and len(s["losses"]) == 10
    ev = client.post("/api/eval").json()
    assert 0.0 <= ev["held_accuracy"] <= 1.0 and len(ev["held_rows"]) == 17
    c = client.post("/api/compare", json={"prompt": "plural of lamb is "}).json()
    assert {"base", "tuned"} <= c.keys()
    chk = client.get("/api/lora-check").json()
    assert chk["base_weight_max_drift"] == 0.0
    assert chk["merge_max_abs_diff"] < 1e-9
    assert all(a["numerical_rank"] <= 2 for a in chk["adapters"])


def test_compare_rejects_unknown_words():
    r = client.post("/api/compare", json={"prompt": "plural of zebra is "})
    assert r.status_code == 400 and "zebra" in r.json()["detail"]


def test_full_mode_has_no_lora_check():
    client.post("/api/reset", json={"mode": "full"})
    assert client.get("/api/lora-check").status_code == 400
    client.post("/api/reset", json={"mode": "lora"})


def test_bad_reset_is_rejected():
    assert client.post("/api/reset", json={"mode": "qlora"}).status_code == 422
