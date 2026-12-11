import random 
from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# State holds the string passed from one node to the next.
class State(TypedDict):
    graph_state: str

# The router returns a node name. The Literal annotation declares the two valid branches.
def decide_mood(state) -> Literal["node_2", "node_3"]:
    
    # Routing functions receive the state, so a branch can depend on the input.
    user_input = state['graph_state'] 
    
    # For this demo, a coin flip selects a branch for the same input.
    if random.random() < 0.5:
        return "node_2"
    
    return "node_3"

# A node reads state and returns the fields it updates. This one adds the shared phrase.
def node_1(state):
    print("---Node 1---")
    return {"graph_state":state['graph_state'] +" I am"}

# Add the happy ending to the shared phrase.
def node_2(state):
    print("---Node 2---")
    return {"graph_state":state['graph_state'] +" happy!"}

# Add the sad ending on the other branch.
def node_3(state):
    print("---Node 3---")
    return {"graph_state":state['graph_state'] +" sad!"}

# Register node names so the router and edges can refer to them.
builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)
builder.add_edge(START, "node_1")
# Route only after node_1 updates the string. Each branch then ends the run.
builder.add_conditional_edges("node_1", decide_mood)
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

# Compile the graph so Studio can load and run it.
graph = builder.compile()
