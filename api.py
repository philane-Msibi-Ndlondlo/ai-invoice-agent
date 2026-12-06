from dotenv import load_dotenv
from fastapi import FastAPI

from app.api.routes import router

load_dotenv()

import os

from contextlib import asynccontextmanager
from langgraph.checkpoint.postgres.aio import (
    AsyncPostgresSaver
)

from app.agents.langgraph_invoice_agent import (
    LangGraphInvoiceAgent
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    async with AsyncPostgresSaver.from_conn_string(
        os.environ["CHECKPOINT_DATABASE_URL"]
    ) as checkpointer:

        await checkpointer.setup()

        app.state.agent = LangGraphInvoiceAgent(
            checkpointer=checkpointer
        )

        yield

app = FastAPI(
    title="AI Invoice Agent",
    description="A read-only AI-powered invoice assistant",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router, prefix="/api")