from langgraph.graph import END, StateGraph
from src.graph.nodes import retrieve, grade_documents, generate
from src.graph.state import AgentState

def get_app():
    workflow = StateGraph(AgentState)

    # Define the nodes
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)

    # Define the edges (The Logic)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("grade_documents", "generate")
    workflow.add_edge("generate", END)

    app = workflow.compile()
    return app