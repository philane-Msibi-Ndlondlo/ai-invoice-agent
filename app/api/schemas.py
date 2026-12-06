from uuid import UUID
from pydantic import BaseModel, Field, ConfigDict


class ChatRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    thread_id: UUID

    message: str = Field(
        min_length=1,
        max_length=4000
    )


class ChatResponse(BaseModel):
    answer: str
    duration: float