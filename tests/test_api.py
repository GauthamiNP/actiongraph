import importlib


def test_upload_and_review(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIONGRAPH_DB", str(tmp_path / "api.db"))
    monkeypatch.setenv("ACTIONGRAPH_EXTRACTOR", "baseline")
    import actiongraph.store, actiongraph.api
    importlib.reload(actiongraph.store); api = importlib.reload(actiongraph.api)
    from fastapi.testclient import TestClient
    c = TestClient(api.app)
    r = c.post("/meetings", data={"title": "Weekly", "meeting_date": "2026-12-01", "series": "w"},
               files={"file": ("t.txt", b"Ana: I'll send the deck by Friday.\nBo: Thanks.")})
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["actions"][0]["owner"] == "Ana" and m["actions"][0]["deadline"] == "2026-12-04"
    aid = m["actions"][0]["id"]
    assert c.post(f"/actions/{aid}/status", json={"status": "done"}).json()["ok"]
    assert c.get("/actions", params={"open_only": True}).json() == []
