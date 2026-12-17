from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from .config import get_settings
from .rag import SYSTEM_PROMPT, search_documentation, search_visual_content


def create_maintidoc_agent():
    settings = get_settings()
    model = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.1,
    )
    try:
        from langgraph.prebuilt import create_react_agent

        return create_react_agent(
            model=model,
            tools=[search_documentation, search_visual_content],
            prompt=SYSTEM_PROMPT,
        )
    except Exception:
        return None


def run_agent(question: str) -> str:
    agent = create_maintidoc_agent()
    if agent is None:
        raise RuntimeError("LangGraph ReAct agent is unavailable.")
    response = agent.invoke({"messages": [HumanMessage(content=question)]})
    messages = response.get("messages", [])
    return str(messages[-1].content).strip() if messages else "Aucune réponse générée."

