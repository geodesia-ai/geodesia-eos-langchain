"""Runnable, LangGraph, tools and middleware, with a fake EOS and a fake chat model."""
import asyncio

import pytest
from fake_eos import KEY
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.load import dumps
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import create_retriever_tool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from test_common import D, F, Q, T

from langchain_geodesia_eos import EOSMiddleware, EOSState, EOSVerifier, context_node, eos_rag, eos_tools, route_on_action, verify_node
from langchain_geodesia_eos.agent import sources


class Model(BaseChatModel):
    replies: list
    _llm_type = "fake"
    def bind_tools(self, tools, **k): return self
    def _generate(self, messages, stop=None, run_manager=None, **k):
        r = self.replies.pop(0); return ChatResult(generations=[ChatGeneration(message=AIMessage(r) if isinstance(r, str) else r)])


class Search(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager): return D


def model(*replies): return Model(replies=list(replies))


def call(name="search", **args): return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


SEARCH = create_retriever_tool(Search(), "search", "Search the leaflets.", response_format="content_and_artifact")
X = {"question": Q, "answer": F, "documents": D}


def test_verifier(eos):
    assert not EOSVerifier(eos).invoke(X)["deliverable"]
    v = EOSVerifier(eos, model(T)).invoke(X); assert v["deliverable"] and v["rewritten"] == [F]
    assert [v["action"] for v in EOSVerifier(eos).batch([X, {**X, "answer": T}])] == ["REGENERATE", "ACCEPT"]
    assert KEY not in dumps(EOSVerifier(eos)) + repr(EOSVerifier(eos))


async def test_verifier_async(eos):
    V = await asyncio.gather(*(EOSVerifier(eos, model(T)).ainvoke(X) for _ in range(3))); assert all(v["deliverable"] and v["rewritten"] == [F] for v in V)


def test_rag(eos, fake):
    s = eos_rag(Search(), model(F, T), eos).invoke({"question": Q}); assert s["output"].startswith(T) and s["answer"] == F and s["eos"]["rewritten"] == [F] and s["context"]["enough"]
    fake.enough = False; s = eos_rag(Search(), model(F, F), eos).invoke({"question": Q}); assert F not in s["output"].split("\n---\n")[0] and len(s["documents"]) == 2


async def test_rag_async_and_stream(eos):
    assert (await eos_rag(Search(), model(F, T), eos).ainvoke({"question": Q}))["eos"]["deliverable"]
    assert [x async for x in eos_rag(Search(), model(F, T), eos).astream({"question": Q}, stream_mode="messages")] == []    # no draft in the stream


def graph(eos, **k):
    g = StateGraph(EOSState); g.add_node("context", context_node(eos)); g.add_node("verify", verify_node(eos)); g.add_node("repair", lambda s: {"answer": k["repair"]}); g.add_node("person", lambda s: {})
    g.add_edge(START, "context"); g.add_edge("context", "verify"); g.add_conditional_edges("verify", route_on_action({"ACCEPT": END, "REGENERATE": "repair"}, otherwise="person")); g.add_edge("repair", "verify"); g.add_edge("person", END)
    return g.compile(checkpointer=InMemorySaver())


def test_routing(eos, fake):
    g, c = graph(eos, repair=T), {"configurable": {"thread_id": "1"}}
    for _ in range(2): s = g.invoke(X, c); assert s["eos"]["action"] == "ACCEPT" and s["rounds"] == 2                     # the second question starts again from zero
    path = lambda g, x: [n for u in g.stream(x, {"configurable": {"thread_id": "2"}}, stream_mode="updates") for n in u]
    assert path(graph(eos, repair=F), X) == ["context", "verify", "repair", "verify", "person"]                          # it does not turn for ever
    fake.action = "REVIEW"; assert path(graph(eos, repair=T), {**X, "answer": T}) == ["context", "verify", "person"]
    r = route_on_action({"ACCEPT": "ok", "FLAG": "flag"}); assert r({"eos": {"action": "ACCEPT", "deliverable": False}}) == "flag" and r({"eos": {"action": "NOT_VERIFIED", "deliverable": False}}) == END
    with pytest.raises(ValueError): route_on_action({"accept": "x"})


async def test_tools(eos, fake):
    t = {x.name: x for x in eos_tools(eos)}; P = [{"text": D[0].page_content, "title": "Leaflet"}]
    assert "load_documents" not in t and "load_documents" in [x.name for x in eos_tools(eos, load=True)]
    m = t["verify_answer"].invoke({"type": "tool_call", "id": "1", "name": "verify_answer", "args": {"question": Q, "answer": F, "documents": P}}); assert m.artifact["action"] == "REGENERATE" and "🔴" in m.content
    assert "enough" in await t["check_context"].ainvoke({"question": Q, "documents": P}) and "ready" in t["eos_status"].invoke({})
    assert "intact yes" in t["memory_and_receipts"].invoke({"what": "receipt", "evaluation_id": "ev_1"}) and "Better" in t["correct_prompt"].invoke({"prompt_template": "[[CONTEXT]]", "documents": P, "answer": F})
    assert "From the graph" not in t["check_context"].invoke({"question": Q, "documents": P}); fake.enough = False; assert "5 euro" in t["check_context"].invoke({"question": Q, "documents": P})
    assert "Do not use, off topic: Parking" in t["check_context"].invoke({"question": Q, "documents": [*P, {"text": "Visitor parking is behind.", "title": "Parking"}]})


def agent(eos, *replies, tools=(SEARCH,), **k): return create_agent(model(*replies), list(tools), middleware=[EOSMiddleware(eos, **k)])


def ask(a): return {"messages": [HumanMessage(a)]}


def test_middleware(eos, fake):
    s = agent(eos, call(query="x"), T).invoke(ask(Q)); assert s["eos"]["action"] == "ACCEPT" and s["messages"][-1].text.startswith(T) and "**With EOS**" in s["messages"][-1].text and fake.bodies("/v2/evaluate")[0]["question"] == Q
    s = agent(eos, call(query="x"), F, T).invoke(ask(Q)); assert s["eos"]["rewritten"] == [F] and s["eos"]["deliverable"]
    s = agent(eos, call(query="x"), F, rewrite=False).invoke(ask(Q)); assert not s["eos"]["deliverable"] and not s["messages"][-1].text.startswith(F) and all(m.text != F for m in s["messages"])
    s = agent(eos, "Hello.").invoke(ask("Hi")); assert s["eos"]["action"] == "NOT_VERIFIED" and "not verified" in s["messages"][-1].text                    # no documents
    s = agent(eos.with_options(eos=False), F).invoke(ask(Q)); assert s["eos"]["action"] == "OFF"


async def test_middleware_async_and_stream(eos):
    s = await agent(eos, call(query="x"), F, T).ainvoke(ask(Q)); assert s["eos"]["rewritten"] == [F] and s["eos"]["deliverable"]
    out = [m async for m, _ in agent(eos, call(query="x"), F, T).astream(ask(Q), stream_mode="messages") if m.type.startswith(("ai", "AI")) and m.text]
    assert len(out) == 1 and out[0].text.startswith(T)                                                                    # only the checked text, once
    out = [m for m, _ in agent(eos, call(query="x"), F, T).stream(ask(Q), stream_mode="messages") if m.type.startswith(("ai", "AI")) and m.text]; assert len(out) == 1


def test_middleware_sources():
    m = lambda text, name, **k: ToolMessage(text, tool_call_id="1", name=name, **k)
    M = [HumanMessage("old"), m("old text", "search"), HumanMessage("new"), m("a", "search", artifact=D), m("b", "weather"), m("report", "verify_answer"), m("broken", "search", status="error")]
    assert sources(M) == ("new", D + [{"text": "b", "title": "weather"}]) and sources(M, ["weather"])[1] == [{"text": "b", "title": "weather"}]
    assert sources(M[:3]) == ("new", [{"text": "old text", "title": "search"}])


def test_structured_output_is_not_called_verified(eos):
    from pydantic import BaseModel
    class Out(BaseModel): days: int
    a = create_agent(model(call("Out", days=60)), [], response_format=ToolStrategy(Out), middleware=[EOSMiddleware(eos)])
    s = a.invoke(ask(Q)); assert s["structured_response"].days == 60 and s["eos"]["action"] == "NOT_VERIFIED"


async def test_many_at_once(eos):
    """More answers at once than the common threads of asyncio, with a model that has no async code: nobody waits for ever."""
    n = 60; V = await asyncio.wait_for(asyncio.gather(*(EOSVerifier(eos, model(T)).ainvoke(X) for _ in range(n))), 60); assert all(v["deliverable"] for v in V)


async def test_the_agent_reads_a_clean_context(eos, fake):
    """Off topic Documents of a retriever tool never reach the model; the result of a tool without Documents is not touched."""
    seen, park = [], Document(page_content="Visitor parking is behind the building.", metadata={"title": "Parking"})
    class Mixed(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager): return [park, *D]
    class Reader(Model):
        def _generate(self, messages, stop=None, run_manager=None, **k): seen.append(messages); return super()._generate(messages, stop, run_manager, **k)
    @tool
    def free_places() -> str:
        """Free places."""
        return "parking: 40"
    S = create_retriever_tool(Mixed(), "search", "Searches.", response_format="content_and_artifact")
    for run in ("sync", "async", "off", "no_clean"):
        seen.clear(); fake.calls.clear(); e = eos.with_options(eos=False) if run == "off" else eos
        two = AIMessage("", tool_calls=[{"name": "search", "args": {"query": "x"}, "id": "1"}, {"name": "free_places", "args": {}, "id": "2"}])
        a = create_agent(Reader(replies=[two, T]), [S, free_places], middleware=[EOSMiddleware(e, clean_context=run != "no_clean")]); q = {"messages": [HumanMessage(Q)]}
        r = await a.ainvoke(q) if run == "async" else a.invoke(q); read = {m.name: m.content for m in seen[-1] if isinstance(m, ToolMessage)}
        clean = run in ("sync", "async"); assert ("behind the building" in read["search"]) != clean and D[0].page_content in read["search"] and read["free_places"] == "parking: 40"
        m = next(m for m in r["messages"] if isinstance(m, ToolMessage) and m.name == "search"); assert len(m.artifact) == len(D) + 1 and "behind the building" in m.content and "eos_clean" not in r          # the conversation keeps it: it may answer the next question
        if clean: assert "behind the building" not in str(fake.bodies("/v2/evaluate")[-1]) and len(fake.bodies("/v2/before-answer")) == 1
