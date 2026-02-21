from typing import Annotated, List, TypedDict,Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    documents: List[str]
    domain: str
    last_domain: str | None
    sources: List[str]
    last_intent:Optional[str]   
    prferences:dict
    query:str
    last_answer_focus: Optional[str]