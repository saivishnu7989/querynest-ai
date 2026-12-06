from fastapi import FastAPI
from src.api.routes.documents import router as documents_router

app = FastAPI(
    title="QueryNest AI",
    description=(
        "A document-based AI assistant powered by " "Retrieval-Augmented Generation."
    ),
    version="1.0.0",
)

# Register the documents router
app.include_router(documents_router)
@app.get("/", tags=["General"])
def root():
    return {
        "message": "Welcome to QueryNest AI",
        "status": "running",
    }


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "QueryNest AI API",
    }
