import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

from langgraph.graph import (
    StateGraph, MessagesState, START, END
)

from langgraph.prebuilt import (
    ToolNode, tools_condition
)

from app.tools.langchain_invoice_tools import (
    LANGCHAIN_INVOICE_TOOLS
)

class LangGraphInvoiceAgent:

    def __init__(self, checkpointer=None):

        self.model = ChatOpenAI(
            model=os.environ["OPENAI_MODEL"],
            use_responses_api=True
        )

        self.instructions = """
        You are a read-only invoice assistant.
        Use tools to retrieve invoice information.
        Never invent financial information.
        Report financial amounts in ZAR.
        """

        self.model_with_tools = self.model.bind_tools(
            LANGCHAIN_INVOICE_TOOLS
        )

        self.graph = self.build_graph(checkpointer)

    def model_node(self, state: MessagesState):
        response = self.model_with_tools.invoke([
            SystemMessage(content=self.instructions),
            *state["messages"]
        ])

        return {"messages": [response]}

    def build_graph(self, checkpointer=None):
        builder = StateGraph(MessagesState)

        builder.add_node("model", self.model_node)

        builder.add_node(
            "tools",
            ToolNode(LANGCHAIN_INVOICE_TOOLS)
        )

        builder.add_edge(START, "model")

        builder.add_conditional_edges(
            "model",
            tools_condition,
            {
                "tools": "tools",
                "__end__": END
            }
        )

        builder.add_edge("tools", "model")

        return builder.compile(
            checkpointer=checkpointer
        )

    def chat(self, message: str) -> str:
        result = self.graph.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": message
                    }
                ]
            },
            config={"recursion_limit": 25}
        )

        return result["messages"][-1].text

    async def achat(self, message: str, thread_id: str) -> str:

        result = await self.graph.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": message
                    }
                ]
            },
            config={
                "configurable": {
                    "thread_id": thread_id
                },
                "recursion_limit": 25
            }
        )

        return result["messages"][-1].text

    async def stream_chat(self, message: str, thread_id: str):

        async for chunk in self.graph.astream(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": message
                        }
                    ]
                },
                config={
                    "configurable": {
                        "thread_id": thread_id
                    },
                    "recursion_limit": 25
                },
                stream_mode="messages",
                version="v2"
        ):

            if chunk["type"] == "messages":

                token, metadata = chunk["data"]

                if metadata.get("langgraph_node") == "model":
                    if token.text:
                        yield token.text