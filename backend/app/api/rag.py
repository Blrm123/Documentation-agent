"""
app/api/rag.py
---------------
RAG (Retrieval Augmented Generation) API endpoints.

Exposes four HTTP endpoints:

POST /api/rag/bootstrap
    Trigger a full initial index build for a repository.
    Must be called once after a repository is cloned/synced before any
    incremental pipeline or retrieve calls will return useful results.

POST /api/rag/retrieve
    Synchronous retrieval from pre-built indexes.
    Accepts a SemanticQuery JSON body and returns a ContextPackage JSON body.
    Can be called by external agents or services that need code context
    without triggering a full webhook flow.

GET /api/rag/status/{repository_name}
    Returns real-time indexing status for a specific repository.

GET /api/rag/knowledge-base
    Returns all repositories that have embeddings stored in the vector store.

No business logic. No filesystem access. Delegates entirely to RAGService
and the underlying rag/ pipelines.
"""

import json
import logging
import os


from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag.config.settings import RAGSettings
from rag.pipeline.retrieval_pipeline import RetrievalPipeline
from rag.schemas.query import SemanticQuery
from services.rag_service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter()

# One shared RAGService instance for all API calls.
# Construction is cheap (no I/O at init time).
_rag_service = RAGService()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class BootstrapRequest(BaseModel):
    """Request body for POST /api/rag/bootstrap."""

    repository_name: str = Field(
        ...,
        description="Full repository name, e.g. 'owner/repo'.",
    )
    repository_path: str = Field(
        ...,
        description=(
            "Local filesystem path to the cloned repository. "
            "Must already exist on disk."
        ),
    )
    commit_sha: str = Field(
        default="HEAD",
        description="Commit SHA to tag the index with.",
    )


class BootstrapResponse(BaseModel):
    """Response body for POST /api/rag/bootstrap."""

    status: str
    message: str
    repository_name: str


class RetrieveRequest(BaseModel):
    """
    Request body for POST /api/rag/retrieve.

    Minimum required fields are ``repository``, ``commit_sha``, and
    ``query_text``. All other fields improve retrieval quality but are
    optional for external callers.
    """

    repository: str = Field(
        ...,
        description="Repository name, e.g. 'owner/repo'.",
    )
    commit_sha: str = Field(
        ...,
        description="Commit SHA context for retrieval.",
    )
    query_text: str = Field(
        ...,
        min_length=1,
        description="Natural language retrieval query.",
    )
    changed_files: list[str] = Field(
        default_factory=list,
        description="Files modified in the commit (improves filtering).",
    )
    modified_symbols: list[str] = Field(
        default_factory=list,
        description="Function/class/method names modified in the commit.",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Keywords for BM25 keyword retrieval.",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of chunks to return.",
    )
    similarity_threshold: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score.",
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/bootstrap",
    status_code=status.HTTP_200_OK,
    summary="Bootstrap RAG Indexes",
    description=(
        "Builds the full initial FAISS, BM25, and dependency-graph indexes "
        "for a repository from scratch. Run this once after cloning or syncing "
        "a repository. Subsequent GitHub push webhooks will perform incremental "
        "updates automatically."
    ),
    tags=["RAG"],
    response_model=BootstrapResponse,
)
async def bootstrap_repository(request: BootstrapRequest) -> BootstrapResponse:
    """
    Trigger a full index bootstrap for a repository.

    Args:
        request: Bootstrap request with repository_name, repository_path,
                 and optional commit_sha.

    Returns:
        BootstrapResponse: Confirmation with status and repository name.

    Raises:
        HTTPException 500: If the bootstrap pipeline fails fatally.
    """
    logger.info(
        "RAG bootstrap requested: repo=%s  path=%s  sha=%s",
        request.repository_name,
        request.repository_path,
        request.commit_sha,
    )

    try:
        rag = RAGService(repository_name=request.repository_name)
        rag.index_repository(
            repo_path=request.repository_path,
            commit_sha=request.commit_sha,
        )
    except Exception as exc:
        logger.error("RAG bootstrap failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Bootstrap failed: {exc}",
        ) from exc

    logger.info("RAG bootstrap completed: repo=%s", request.repository_name)
    return BootstrapResponse(
        status="ok",
        message=(
            f"Bootstrap completed for '{request.repository_name}'. "
            "FAISS, BM25, and dependency-graph indexes are ready."
        ),
        repository_name=request.repository_name,
    )


@router.post(
    "/retrieve",
    status_code=status.HTTP_200_OK,
    summary="Retrieve RAG Context",
    description=(
        "Performs synchronous hybrid retrieval (FAISS + BM25 + dependency graph) "
        "for the given semantic query and returns a ranked ContextPackage. "
        "The repository must have been bootstrapped first. "
        "Can be called by external agents that need code context without "
        "triggering a full GitHub webhook flow."
    ),
    tags=["RAG"],
)
async def retrieve_context(request: RetrieveRequest) -> JSONResponse:
    """
    Perform synchronous hybrid retrieval for a semantic query.

    Args:
        request: RetrieveRequest with repository, commit_sha, and query_text.

    Returns:
        JSONResponse: Serialised ContextPackage with ranked retrieval results.

    Raises:
        HTTPException 500: If retrieval fails fatally.
        HTTPException 404: If no context is found (empty result set).
    """
    logger.info(
        "RAG retrieve requested: repo=%s  sha=%s  query='%s'",
        request.repository,
        request.commit_sha,
        request.query_text[:80],
    )

    try:
        semantic_query = SemanticQuery(
            repository=request.repository,
            commit_sha=request.commit_sha,
            query_text=request.query_text,
            changed_files=request.changed_files,
            modified_symbols=request.modified_symbols,
            keywords=request.keywords,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
        )

        pipeline = RetrievalPipeline(repository=request.repository)
        context_package = pipeline.retrieve(semantic_query)

    except Exception as exc:
        logger.error("RAG retrieve failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval failed: {exc}",
        ) from exc

    logger.info(
        "RAG retrieve completed: repo=%s  chunks=%d",
        request.repository,
        context_package.metadata.total_retrieved_chunks,
    )

    # Serialise the Pydantic model to JSON-compatible dict
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=context_package.model_dump(mode="json"),
    )


@router.get(
    "/status/{repository_name:path}",
    status_code=status.HTTP_200_OK,
    summary="Get RAG Index Status for a Repository",
    description=(
        "Returns real-time indexing status for a specific repository: "
        "whether it has been bootstrapped, how many vectors are stored, "
        "and which vector store backend (pinecone or faiss) is active."
    ),
    tags=["RAG"],
)
async def get_rag_status(repository_name: str) -> JSONResponse:
    """
    Return real-time RAG status for a given repository.

    Args:
        repository_name: Full repo name, e.g. 'owner/repo'.

    Returns:
        JSONResponse with indexing status details.
    """
    logger.info("RAG status requested: repo=%s", repository_name)

    rag_settings = RAGSettings()
    backend = rag_settings.vector_store_backend
    vector_count = 0
    indexed = False
    details: dict = {}

    try:
        if backend == "pinecone":
            from pinecone import Pinecone  # type: ignore[import-untyped]

            api_key = rag_settings.pinecone_api_key
            index_name = rag_settings.pinecone_index_name
            if api_key and index_name:
                pc = Pinecone(api_key=api_key)
                index = pc.Index(index_name)
                stats = index.describe_index_stats()
                ns_stats = stats.namespaces or {}
                if repository_name in ns_stats:
                    vector_count = ns_stats[repository_name].vector_count or 0
                    indexed = vector_count > 0
                details = {
                    "pinecone_index": index_name,
                    "namespace": repository_name,
                    "total_index_vectors": stats.total_vector_count,
                }
        else:
            # FAISS — check if storage files exist on disk
            slug = repository_name.replace("/", "_")
            faiss_path = rag_settings.storage_root / "faiss" / slug / "index.faiss"
            indexed = faiss_path.exists()
            vector_count = -1  # FAISS doesn't expose count easily without loading
            details = {"faiss_path": str(faiss_path)}

    except Exception as exc:
        logger.warning("RAG status check failed for repo=%s: %s", repository_name, exc)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "repository": repository_name,
                "indexed": False,
                "vector_count": 0,
                "backend": backend,
                "error": str(exc),
            },
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "repository": repository_name,
            "indexed": indexed,
            "vector_count": vector_count,
            "backend": backend,
            **details,
        },
    )


@router.get(
    "/knowledge-base",
    status_code=status.HTTP_200_OK,
    summary="List All Embedded Repositories",
    description=(
        "Returns every repository that has been bootstrapped into the vector "
        "store (Pinecone namespaces or FAISS files). "
        "Includes real vector counts, file counts from the sidecar, and the "
        "active backend. Use this to show the 'Knowledge Base' in the frontend."
    ),
    tags=["RAG"],
)
async def list_knowledge_base() -> JSONResponse:
    """
    Return all repositories that have embeddings stored.

    For Pinecone: reads namespace stats from the cloud index.
    For FAISS: scans the local storage directory for index files.
    """
    logger.info("Knowledge base list requested")

    rag_settings = RAGSettings()
    backend = rag_settings.vector_store_backend
    repos: list[dict] = []

    try:
        if backend == "pinecone":
            from pinecone import Pinecone  # type: ignore[import-untyped]

            api_key = rag_settings.pinecone_api_key
            index_name = rag_settings.pinecone_index_name

            if not api_key or not index_name:
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content={
                        "backend": backend,
                        "repos": [],
                        "error": "Pinecone not configured",
                    },
                )

            pc = Pinecone(api_key=api_key)
            index = pc.Index(index_name)
            stats = index.describe_index_stats()
            namespaces = stats.namespaces or {}

            # Sidecar directory holds full chunk content alongside Pinecone vectors
            sidecar_root = rag_settings.storage_root / "pinecone"

            for namespace, ns_info in namespaces.items():
                vector_count = ns_info.vector_count or 0
                file_count = 0
                chunk_count_sidecar = 0

                # Try to read sidecar for file-level metadata
                slug = namespace.replace("/", "_")
                sidecar_path = sidecar_root / slug / "chunks.json"
                if sidecar_path.exists():
                    try:
                        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
                        chunks: dict = payload.get("chunks", {})
                        chunk_count_sidecar = len(chunks)
                        file_count = len(
                            {
                                c.get("metadata", {}).get("file_path", "")
                                for c in chunks.values()
                                if c.get("metadata", {}).get("active", True)
                            }
                        )
                    except Exception:
                        pass  # sidecar unreadable — fall back to vector counts

                repos.append(
                    {
                        "repository": namespace,
                        "vector_count": vector_count,
                        "file_count": file_count,
                        "chunk_count": chunk_count_sidecar or vector_count,
                        "indexed": vector_count > 0,
                        "backend": backend,
                        "pinecone_index": index_name,
                    }
                )

        else:
            # FAISS backend — scan local storage dirs
            faiss_root = rag_settings.storage_root / "faiss"
            if faiss_root.exists():
                for slug_dir in faiss_root.iterdir():
                    if not slug_dir.is_dir():
                        continue
                    if not (slug_dir / "index.faiss").exists():
                        continue
                    # Convert slug back to repo name (best-effort: first _ → /)
                    repo_name = slug_dir.name.replace("_", "/", 1)
                    repos.append(
                        {
                            "repository": repo_name,
                            "vector_count": -1,
                            "file_count": -1,
                            "chunk_count": -1,
                            "indexed": True,
                            "backend": backend,
                        }
                    )

    except Exception as exc:
        logger.error("Knowledge base list failed: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"backend": backend, "repos": [], "error": str(exc)},
        )

    logger.info("Knowledge base: found %d embedded repo(s)", len(repos))
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"backend": backend, "repos": repos},
    )


@router.delete(
    "/knowledge-base/{repository_name:path}",
    status_code=status.HTTP_200_OK,
    summary="Delete a Repository from the Knowledge Base",
    description="Erases all vectors and local sidecar caches for the given repository.",
    tags=["RAG"],
)
async def delete_knowledge_base_repo(repository_name: str) -> JSONResponse:
    """
    Delete a repository from the RAG knowledge base.
    """
    success = _rag_service.delete_repository(repository_name)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete repository '{repository_name}' from knowledge base.",
        )
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"status": "deleted", "repository": repository_name},
    )
