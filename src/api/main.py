from fastapi import FastAPI
from src.api.routes.questions import router as questions_router
from src.api.dependencies import lifespan
from src.api.routes.documents import router as documents_router

app = FastAPI(
    title="QueryNest AI",
    description=(
        "A document-based AI assistant powered by " "Retrieval-Augmented Generation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(documents_router)
app.include_router(questions_router)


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
