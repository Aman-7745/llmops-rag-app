from fastapi import APIRouter

from api.schemas import AppHealthResponse, DependencyHealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=AppHealthResponse)
def health() -> AppHealthResponse:
    return AppHealthResponse(message="RAG API is healthy")


@router.get("/health/dependencies", response_model=DependencyHealthResponse)
def dependency_health() -> DependencyHealthResponse:
    llm_health = "healthy"
    llm_error = None
    retriever_health = "healthy"
    retriever_error = None

    try:
        from app.rag_workflow import llm
        llm.model_name
    except Exception as exc:  # pragma: no cover - depends on external services
        llm_health = "unhealthy"
        llm_error = str(exc)

    try:
        from app.rag_workflow import get_retriever
        get_retriever()
    except Exception as exc:  # pragma: no cover - depends on local vector store
        retriever_health = "unhealthy"
        retriever_error = str(exc)

    return DependencyHealthResponse(
        llm_health=llm_health,
        llm_error=llm_error,
        retriever_health=retriever_health,
        retriever_error=retriever_error,
    )
