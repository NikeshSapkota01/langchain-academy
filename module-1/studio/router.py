from academy_support import chat_model
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

# The function signature describes the multiplication inputs Bedrock can request.
def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

# Offer multiply to the model when it answers a user message.
llm = chat_model()
llm_with_tools = llm.bind_tools([multiply])

# The model node reads message state and appends the reply for the router to inspect.
def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# The model node can answer directly or hand the tool request to ToolNode.
builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode([multiply]))
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges(
    "tool_calling_llm",
    # A tool request leads to the tools node. A direct answer ends the run.
    tools_condition,
)
# Finish after the tool returns its ToolMessage to the graph state.
builder.add_edge("tools", END)

# Compile the graph so Studio can load and run it.
graph = builder.compile()
