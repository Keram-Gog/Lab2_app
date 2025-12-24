from fastapi import FastAPI, HTTPException
import redis
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

REDIS_HOST = "redis-master"
REDIS_PORT = 6379
QDRANT_HOST = "qdrant"
QDRANT_PORT = 6333

COLLECTION_NAME = "test_vectors"

r = None
qdrant = None


def get_redis():
    global r
    if r is None:
        try:
            r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
            r.ping()
            logger.info("Redis connected successfully")
        except Exception as e:
            logger.warning(f"Redis unavailable: {e}")
            r = None
    return r


def get_qdrant():
    global qdrant
    if qdrant is None:
        try:
            qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
            qdrant.get_collections()
            logger.info("Qdrant connected successfully")
        except Exception as e:
            logger.warning(f"Qdrant unavailable: {e}")
            qdrant = None
    return qdrant


@app.get("/health")
def health():
    redis_ok = get_redis() is not None
    qdrant_ok = get_qdrant() is not None
    status = {"redis": redis_ok, "qdrant": qdrant_ok}
    if all(status.values()):
        return {"status": "ok", **status}
    raise HTTPException(status_code=500, detail=status)


@app.get("/cache")
def cache():
    client = get_redis()
    if not client:
        raise HTTPException(status_code=503, detail="Redis not available")
    client.set("test", "hello")
    return {"cache": client.get("test")}


@app.post("/add-vector")
def add_vector(id: int, x: float, y: float, z: float):
    client = get_qdrant()
    if not client:
        raise HTTPException(status_code=503, detail="Qdrant not available")

    try:
        client.get_collection(COLLECTION_NAME)
    except Exception:
        client.recreate_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={"size": 3, "distance": "Cosine"},
        )

    try:
        point = PointStruct(id=id, vector=[x, y, z], payload={"source": "api"})
        client.upsert(collection_name=COLLECTION_NAME, points=[point])
        return {"status": "ok", "id": id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search-vector")
def search_vector(x: float, y: float, z: float, limit: int = 3):
    client = get_qdrant()
    if not client:
        raise HTTPException(status_code=503, detail="Qdrant not available")

    try:
        results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=[x, y, z],
            limit=limit,
        )

        formatted = []
        for item in results:
            if hasattr(item, "dict") and callable(getattr(item, "dict")):
                formatted.append(item.dict())
            elif isinstance(item, dict):
                formatted.append(item)
            else:
                try:
                    formatted.append(item.__dict__)
                except Exception:
                    formatted.append(item)

        return {"results": formatted}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
