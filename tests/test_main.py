from fastapi.testclient import TestClient
from app.main import app


def test_health_and_probes():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/live_check").json() == {"status": "alive"}
        assert client.get("/ready_check").json() == {"status": "ready"}


def test_predict_endpoint():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    with TestClient(app) as client:
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["predicted_class"] == "setosa"
        assert "X-Process-Time-Ms" in res.headers


def test_full_crud_lifecycle():
    create_payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    update_payload = {
        "sepal_length": 6.5,
        "sepal_width": 3.0,
        "petal_length": 5.2,
        "petal_width": 2.0,
    }

    with TestClient(app) as client:
        # CREATE
        create_res = client.post("/items", json=create_payload)
        assert create_res.status_code == 201
        created = create_res.json()
        item_id = created["id"]
        assert created["predicted_class"] == "setosa"

        # READ ALL
        list_res = client.get("/items")
        assert list_res.status_code == 200
        assert len(list_res.json()) == 1

        # READ ONE
        get_res = client.get(f"/items/{item_id}")
        assert get_res.status_code == 200
        assert get_res.json()["id"] == item_id

        # UPDATE
        put_res = client.put(f"/items/{item_id}", json=update_payload)
        assert put_res.status_code == 200
        assert put_res.json()["predicted_class"] == "virginica"

        # DELETE
        del_res = client.delete(f"/items/{item_id}")
        assert del_res.status_code == 200

        # VERIFY DELETED
        missing_res = client.get(f"/items/{item_id}")
        assert missing_res.status_code == 404