import os

from langchain_openai import ChatOpenAI
from langchain.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.tools.langchain_invoice_tools import (
    LANGCHAIN_INVOICE_TOOLS
)
import json
from langchain_core.messages import AIMessage
from langchain_core.messages import ToolMessage
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from uuid import uuid4
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware
)

from app.middleware.invoice_middleware import (
    monitor_tool_execution,
    handle_invoice_errors
)

class LangChainInvoiceAgent:

    def __init__(self) -> None:

        self.model = ChatOpenAI(
            model=os.environ["OPENAI_MODEL"],
            use_responses_api=True
        )

        self.model_with_tools = self.model.bind_tools(
            LANGCHAIN_INVOICE_TOOLS
        )

        self.checkpointer = InMemorySaver()

        self.tools = {
            tool.name: tool
            for tool in LANGCHAIN_INVOICE_TOOLS
        }

        self.instructions = """
        You are a read-only AI invoice assistant.
        Help users understand invoice information.
        Never invent invoice records or financial amounts.
        Use ZAR when providing financial examples.
        Explain when requested information is unavailable.
        """

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.instructions),
            ("human", "{question}")
        ])

        self.agent = create_agent(
            model=self.model,
            tools=LANGCHAIN_INVOICE_TOOLS,
            system_prompt=self.instructions,
            checkpointer=self.checkpointer,
            middleware=[
                ModelCallLimitMiddleware(
                    run_limit=10,
                    exit_behavior="end"
                ),
                ToolCallLimitMiddleware(
                    run_limit=20,
                    exit_behavior="continue"
                ),
                monitor_tool_execution,
                handle_invoice_errors
            ]
        )

        self.thread_id = str(uuid4())

        self.config = {
            "configurable": {
                "thread_id": self.thread_id
            },
            "recursion_limit": 25
        }

    def new_conversation(self) -> None:

        self.thread_id = str(uuid4())

        self.config["configurable"]["thread_id"] = (
            self.thread_id
        )

    def chat(self, message: str) -> str:

        result = self.agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": message
                    }
                ]
            },
            config=self.config
        )

        print(result.keys())

        for item in result["messages"]:

            if isinstance(item, AIMessage):
                print("Tool calls:", item.tool_calls)

                print("Token usage:", item.usage_metadata)

        return result["messages"][-1].text