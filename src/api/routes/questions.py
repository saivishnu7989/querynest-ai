import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.api.dependencies import get_rag_pipeline
from src.rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Question Answering"])


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="Question to ask about uploaded documents.",
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of relevant chunks to retrieve.",
    )


@router.post("/ask")
def ask_question(
    request: QuestionRequest,
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
):
    try:
        result = pipeline.answer_question(
            question=request.question,
            top_k=request.top_k,
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception:
        logger.exception("Question answering failed.")

    raise HTTPException(
        status_code=500,
        detail="Unable to generate an answer. Please try again.",
    )
