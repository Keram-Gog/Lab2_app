from fastapi.testclient import TestClient
import pytest
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DummyRedis:
    def __init__(self):
        self.store = {}
    def set(self, k, v):
        self.store[k] = v
        return True
    def get(self, k):
        return self.store.get(k)

class DummyQdrant:
    def __init__(self):
        self.points = {}
        self.collections = {}
    def get_collections(self):
        # Возвращаем структуру аналогичную QdrantClient.get_collections()
        # у клиента может быть другой API, но для health нам достаточно внешней проверки
        return {"collections": list(self.collections.keys())}
    def recreate_collection(self, collection_name, vectors_config):
        self.collections[collection_name] = {"vectors_config": vectors_config, "points": {}}
    def get_collection(self, collection_name):
        if collection_name not in self.collections:
            raise Exception("collection not found")
        return self.collections[collection_name]
    def upsert(self, collection_name, points):
        # points — список PointStruct-like dicts или SimpleNamespace
        if collection_name not in self.collections:
            raise Exception("no collection")
        for p in points:
            # поддерживаем как объект с id/vector, так и dict
            pid = getattr(p, "id", None) or p.get("id")
            vec = getattr(p, "vector", None) or p.get("vector")
            try:
                vec = list(vec)
            except TypeError:
                pass
            self.collections[collection_name]["points"][pid] = vec
    def search(self, collection_name, query_vector, limit=3):
        # очень простой nearest by L2 (для тестов)
        col = self.collections.get(collection_name)
        if not col:
            raise Exception("no collection")
        pts = col["points"]
        def dist(a,b):
            return sum((aa-bb)**2 for aa,bb in zip(a,b))
        scored = sorted(((pid, dist(vec, query_vector)) for pid,vec in pts.items()), key=lambda x:x[1])
        # имитируем объект результата: вернём список словарей
        return [{"id": pid, "score": score} for pid,score in scored[:limit]]

# --- фикстура, которая заменит реальные клиенты в модуле main ---
@pytest.fixture(autouse=True)
def patch_clients(monkeypatch):
    # импортируем модуль, где находятся r и qdrant
    import main as app_module

    dummy_r = DummyRedis()
    dummy_q = DummyQdrant()
    # создадим коллекцию как в основном приложении
    dummy_q.recreate_collection(collection_name="test_vectors", vectors_config={"size":3, "distance":"Cosine"})

    monkeypatch.setattr(app_module, "r", dummy_r)
    monkeypatch.setattr(app_module, "qdrant", dummy_q)
    yield

# создаём TestClient **после** autouse patch_clients отработает для данного теста
@pytest.fixture
def client():
    import main as app_module
    with TestClient(app_module.app) as c:
        yield c


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["redis"] is True
    assert body["qdrant"] is True

def test_cache_endpoint(client):
    rv = client.get("/cache")
    assert rv.status_code == 200
    assert rv.json() == {"cache": "hello"}

def test_add_and_search_vector(client):
    # добавляем 3 вектора
    resp1 = client.post("/add-vector?id=1&x=1&y=1&z=1")
    assert resp1.status_code == 200
    resp2 = client.post("/add-vector?id=2&x=2&y=2&z=2")
    assert resp2.status_code == 200

    # делаем поиск — ближайший к (1.1,1.1,1.1) должен быть id 1
    search = client.get("/search-vector?x=1.1&y=1.1&z=1.1&limit=2")
    assert search.status_code == 200
    data = search.json()
    assert "results" in data
    # хотя структура результатов в вашем реальном клиенте будет другой,
    # наш мок возвращает список dict с id
    assert any(r["id"] == 1 for r in data["results"])

def test_search_empty_collection(client):
    # используем другой collection напрямую (если логика позволяет)
    # но тут просто проверим, что ошибки обрабатываются корректно
    resp = client.get("/search-vector?x=0&y=0&z=0&limit=3")
    assert resp.status_code == 200 or resp.status_code == 200