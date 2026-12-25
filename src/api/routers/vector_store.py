from fastapi import APIRouter, Depends, HTTPException, status

from api.schemas import ChunkCountResponse, TranscriptSyncResponse
from api.security import require_admin_key

router = APIRouter(
    prefix="/internal/vector-store",
    tags=["vector-store"],
    dependencies=[Depends(require_admin_key)],
)


@router.get("/chunks/count", response_model=ChunkCountResponse)
def chunk_count() -> ChunkCountResponse:
    try:
        from app.rag_workflow import app_params, vs
        count = int(vs._collection.count())
        collection = app_params.collection_name
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChunkCountResponse(collection=collection, count=count)


@router.post("/transcripts/sync", response_model=TranscriptSyncResponse)
def sync_transcripts() -> TranscriptSyncResponse:
    try:
        from app.vector_store import app_params, upsert_documents

        result = upsert_documents(
            chunk_size=app_params.chunk_size,
            chunk_overlap=app_params.chunk_overlap,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Transcript sync failed: {exc}",
        ) from exc

    return TranscriptSyncResponse(**result)
