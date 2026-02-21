from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import MemorySaver

from src.state import AgentState
from src.router import router_node
from src.nodes import retrieve_node, generate_node

def create_agent():
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)

    graph.add_edge(START, "router")
    graph.add_edge("router", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile(checkpointer=MemorySaver())
