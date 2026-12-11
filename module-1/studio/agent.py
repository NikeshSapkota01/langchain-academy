from langchain_core.messages import SystemMessage
from academy_support import chat_model

from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import tools_condition, ToolNode

# Use ordinary typed Python functions as the agent's arithmetic tools.
def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b

def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

def divide(a: int, b: int) -> float:
    """Divide a and b.

    Args:
        a: first int
        b: second int
    """
    return a / b

tools = [add, multiply, divide]

# Make the tools available to the model on every visit to the assistant node.
llm = chat_model()
llm_with_tools = llm.bind_tools(tools)

# Keep the arithmetic role consistent across turns and tool calls.
sys_msg = SystemMessage(content="You are a helpful assistant tasked with writing performing arithmetic on a set of inputs.")

# The assistant node reads the current conversation and adds the model's reply.
# After a tool runs, the conversation contains its result for the next model call.
def assistant(state: MessagesState):
   return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

# Register nodes for the model's decision and the tool's execution.
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # Continue to the tools for a tool request. A final answer ends the run.
    tools_condition,
)
# Return the result to the assistant so a later calculation can use it.
builder.add_edge("tools", "assistant")

# Compile the graph so Studio can load and run it.
graph = builder.compile()
