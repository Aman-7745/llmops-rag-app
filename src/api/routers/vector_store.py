from fastapi import APIRouter, HTTPException

from api.schemas import ChunkCountResponse

router = APIRouter(prefix="/vector-store", tags=["vector-store"])


@router.get("/chunks", response_model=ChunkCountResponse)
def chunk_count() -> ChunkCountResponse:
    try:
        from app.rag_workflow import app_params, vs
        count = int(vs._collection.count())
        collection = app_params.collection_name
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChunkCountResponse(collection=collection, count=count)
