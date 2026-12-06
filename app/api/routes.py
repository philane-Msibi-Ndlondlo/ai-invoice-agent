from time import perf_counter

from fastapi import APIRouter, Depends
from typing import Annotated
from fastapi import Request
from app.api.schemas import ChatRequest, ChatResponse
from app.agents.langgraph_invoice_agent import (
    LangGraphInvoiceAgent
)

import json
import logging

from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)

router = APIRouter()


async def get_agent(request: Request):
    return request.app.state.agent


@router.get("/health")
def health():
    return {"status": "healthy"}


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    agent: Annotated[
        LangGraphInvoiceAgent,
        Depends(get_agent)
    ]
):

    start = perf_counter()

    answer = await agent.achat(
        request.message,
        str(request.thread_id)
    )

    return ChatResponse(
        answer=answer,
        duration=round(perf_counter() - start, 3)
    )

@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    agent: Annotated[
        LangGraphInvoiceAgent,
        Depends(get_agent)
    ]
):

    async def generate():

        try:
            async for text in agent.stream_chat(
                    request.message,
                    str(request.thread_id)
            ):
                data = json.dumps({"text": text})

                yield f"event: delta\ndata: {data}\n\n"

            yield "event: done\ndata: {}\n\n"

        except Exception:
            logger.exception("Streaming failed")

            yield (
                'event: error\n'
                'data: {"message": "Request failed"}\n\n'
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"}
    )