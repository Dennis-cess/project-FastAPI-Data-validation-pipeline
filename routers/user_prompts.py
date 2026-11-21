from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status   
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from main import PromptRequest
from db.database import get_async_db, get_db
from models.users import User, UserUpdate
from models.users import User, UserCreate

@router.post("/ask", response_model=LLMResponse)
async def ingest_prompt(request: PromptRequest):
    try:
        # Step A: Retrieve relevant context (using your embedding/vector logic)
        # retrieved = top_k(request.prompt, sentences, vectors, k=request.top_k)
        retrieved = [(0.89, "Instrumental variables help when a regressor is correlated with the error term.")]
        
        # Step B: Construct the augmented prompt
        context_block = "\n".join([f"- {text}" for _, text in retrieved])
        augmented_prompt = (
            f"Answer the question using only the context below.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {request.prompt}"
        )

        # Step C: Feed to LLM (e.g., Anthropic, OpenAI, or local model)
        # response = await llm_client.generate(augmented_prompt, temp=request.temperature)
        simulated_llm_output = "You can use instrumental variables to address an endogenous regressor."

        return LLMResponse(
            answer=simulated_llm_output,
            sources=[SourceChunk(score=s, text=t) for s, t in retrieved]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {str(e)}")