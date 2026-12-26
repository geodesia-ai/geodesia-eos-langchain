"""Agents: the functions of EOS as tools, and a middleware for create_agent that checks every final answer."""
from contextlib import contextmanager
from typing import Annotated, Any, Literal, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, ExtendedModelResponse, ModelResponse
from langchain.agents.middleware.types import OmitFromInput
from langchain_core.callbacks import CallbackManager
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables.config import ensure_config, patch_config, var_child_runnable_config
from langchain_core.tools import StructuredTool
from langgraph.types import Command
from pydantic import BaseModel, Field

from .eos import arewriter, rewriter


class Passage(BaseModel):
    text: str = Field(description="The passage, word for word")
    title: str = Field(default="", description="Title or file name of the document")


TOOL_NAMES = ("check_context", "verify_answer", "correct_prompt", "memory_and_receipts", "eos_status", "load_documents")


def eos_tools(eos, load=False):
    """The functions of EOS as tools for an agent. The full result is in the artifact of the ToolMessage.
    load=True adds load_documents: the model can then write into the EOS graph."""
    def rows(P): return [p.model_dump() for p in P]
    def check_context(question: str, documents: list[Passage]):
        """Call BEFORE writing an answer, with the question and the retrieved documents. Says whether the context is enough, which facts are missing, which new searches to run, and whether documents contain hidden instructions."""
        r = eos.check_context(question, rows(documents)); new = r["documents"][len(documents):]
        return r["text"] + "".join(f"\n- Suggested search: {x}" for x in r["searches"][:4]) + "".join(f"\n\nFrom the graph, {d.metadata['title']}:\n{d.page_content}" for d in new), r
    def verify_answer(question: str, answer: str, documents: list[Passage]):
        """Call AFTER writing an answer, with the question, the same documents and the answer word for word. Returns the text that can be given to the person and the outcome of each sentence. Never call an answer verified unless the action is ACCEPT without a flag."""
        v = eos.verify(question, answer, rows(documents)); return v["output"], v
    def correct_prompt(prompt_template: str, documents: list[Passage], answer: str):
        """Given the prompt template with [[CONTEXT]] exactly once, the documents and the wrong answer, returns a corrected prompt to generate again."""
        r = eos.correct_prompt(prompt_template, rows(documents), answer); return r["text"] if r["verified"] else "Not corrected: " + r["message"], r
    def memory_and_receipts(what: Literal["conflicts", "proposals", "history", "to_review", "receipt"], evaluation_id: str = ""):
        """Reads the EOS memory of the application (conflicts between sources, proposals, history, reviews to do) or the signed receipt of an evaluation, which needs evaluation_id."""
        r = eos.receipt(evaluation_id) if what == "receipt" else eos.memory(what); return r["text"], r
    def eos_status():
        """Tells whether the EOS service is ready and which modules are on."""
        r = eos.status(); return r["text"], r
    def load_documents(documents: list[Passage]):
        """Loads documents into the EOS knowledge graph."""
        r = eos.load_documents(rows(documents)); return r["text"], r
    return [StructuredTool.from_function(f, response_format="content_and_artifact") for f in (check_context, verify_answer, correct_prompt, memory_and_receipts, eos_status, load_documents)[:6 if load else 5]]


class EOSAgentState(AgentState):
    eos: NotRequired[Annotated[dict[str, Any], OmitFromInput]]


def _is_source(m, tools): return isinstance(m, ToolMessage) and m.status != "error" and (m.name in tools if tools else m.name not in TOOL_NAMES)


def sources(messages, tools=None):
    """(question, documents) of the last question: the Documents in the artifacts of the tools, otherwise the text the tools returned.
    When no tool ran for the last question, the documents of the latest earlier question that has some."""
    question, docs = None, []
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            if question is None: question = m.text
            if docs: break
        elif _is_source(m, tools):
            a = [d for d in m.artifact if isinstance(d, Document)] if isinstance(m.artifact, (list, tuple)) else []
            docs = (a or ([{"text": m.text, "title": m.name or "tool"}] if m.text.strip() else [])) + docs
    return question or "", docs


@contextmanager
def _hidden_from_stream():
    """The tokens of the draft stay out of stream_mode="messages": as in the PIIMiddleware of LangChain."""
    c = ensure_config(); t = var_child_runnable_config.set(patch_config(c, callbacks=CallbackManager.configure(c.get("callbacks"), inheritable_tags=["nostream"])))
    try: yield
    finally: var_child_runnable_config.reset(t)


class EOSMiddleware(AgentMiddleware):
    """Checks every final answer of create_agent against what the tools returned, before it reaches the state, the stream or the person.
    The full result is in state["eos"]. rewrite: the model of the agent rewrites once what does not hold.
    tools: names of the tools whose results are sources (default: all, except those of eos_tools).
    Put it first in the list of middleware, so that it reads the text after the others have changed it."""
    state_schema = EOSAgentState

    def __init__(self, eos, rewrite=True, tools=None):
        super().__init__(); self.eos, self.rewrite, self.sources_from = eos, rewrite, tools

    def _final(self, response):
        """The final message, or None when the agent goes on with its tools."""
        m = next((m for m in reversed(response.result) if isinstance(m, AIMessage)), None)
        return m if m and (response.structured_response is not None or not m.tool_calls) else None

    def _closed(self, response, m, v):
        if response.structured_response is None: response = ModelResponse(result=[x.model_copy(update={"content": v["output"]}) if x is m else x for x in response.result])
        return ExtendedModelResponse(model_response=response, command=Command(update={"eos": v}))

    def _ask(self, request, response, m):
        q, docs = sources(request.messages, self.sources_from)
        return q, "" if response.structured_response is not None else m.text, docs    # structured output is not checked: NOT_VERIFIED

    def wrap_model_call(self, request, handler):
        with _hidden_from_stream(): r = handler(request)
        m = self._final(r)
        return self._closed(r, m, self.eos.verify(*self._ask(request, r, m), rewrite=rewriter(request.model) if self.rewrite else None)) if m else r

    async def awrap_model_call(self, request, handler):
        with _hidden_from_stream(): r = await handler(request)
        m = self._final(r)
        return self._closed(r, m, await self.eos.averify(*self._ask(request, r, m), rewrite=arewriter(request.model) if self.rewrite else None)) if m else r
