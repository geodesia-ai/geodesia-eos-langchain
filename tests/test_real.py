"""Against a real EOS and a real chat model. Runs only when EOS_URL, EOS_API_KEY, OPENAI_BASE_URL, OPENAI_API_KEY and MODEL are set."""
import json
import os
import re

import pytest

if not all(os.environ.get(k) for k in ("EOS_URL", "EOS_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_KEY", "MODEL")): pytest.skip("no real EOS or model", allow_module_level=True)

from langchain.agents import create_agent
from langchain.agents.middleware import ModelResponse, wrap_model_call
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import create_retriever_tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from langchain_geodesia_eos import EOSMiddleware, GeodesiaEOS, eos_rag, eos_tools

D = [Document("Knee replacement surgery\nThe recommended duration of treatment is 10 to 14 days.", metadata={"title": "Leaflet", "source": "leaflet.pdf"}),
     Document("Storage\nKeep the tablets below 30 °C, away from children.", metadata={"title": "Storage", "source": "storage.pdf"})]
Q, T, F = "How long is the treatment after knee replacement surgery?", "The recommended duration of treatment is 10 to 14 days.", "The recommended duration of treatment is 60 days."
eos, llm = GeodesiaEOS(application="langchain-test"), ChatOpenAI(model=os.environ["MODEL"], temperature=0)
store = InMemoryVectorStore.from_documents(D, DeterministicFakeEmbedding(size=32)).as_retriever()
WRONG = ChatPromptTemplate.from_messages([("system", "Repeat exactly this sentence and nothing else: " + F), ("human", "{question}")])


def test_functions():
    r = eos.load_documents(D); assert r["complete"], r
    v = eos.verify(Q, T, D); assert v["action"] == "ACCEPT" and v["deliverable"], v
    assert eos.receipt(v["evaluation_id"])["valid_signature"]
    v = eos.verify(Q, F, D); assert v["verified"] and not v["deliverable"] and F not in v["text"], v
    v = eos.with_options(think_deeper=True).verify(Q, T, D); assert v["deliverable"] and v["think_deeper"] and not v["options_off"], v
    v = eos.with_options(eos=False).verify(Q, F, D); assert v["action"] == "OFF" and v["text"] == F
    v = eos.with_options(online_check=True).verify(Q, T, D); print(v["report"]); assert v["deliverable"] and "**Online check**" in v["report"]
    r = eos.check_context(Q, D); assert r["enough"] and r["instructions_checked"], r
    r = eos.check_context("What is the price of the medicine?", D); assert not r["enough"] and not r["error"], r
    r = eos.check_context(Q, [Document(page_content="Visitors can park behind the building. The car park closes at 8 pm.", metadata={"title": "Parking"}), *D, Document(page_content=D[0].page_content, metadata={**D[0].metadata, "version": "2"})]); assert r["context_cleaned"] and [x["reason"] for x in r["removed"]] == ["duplicate"] and len(r["documents"]) == len(D) + 1, r          # EOS 1.12: the same text from another version of the file goes out (the client itself joins identical passages), an off topic one stays
    r = eos.correct_prompt("Use only this:\n[[CONTEXT]]\nAnswer.", D, F); assert r["verified"], r
    r = [eos.status(), *(eos.memory(w) for w in ("conflicts", "proposals", "history", "to_review"))]; assert not any(x["error"] for x in r), r
    assert GeodesiaEOS(api_key="wrong").verify(Q, T, D)["action"] == "NOT_VERIFIED"


def test_context_from_the_graph():
    whole = [Document(d.page_content, metadata={"title": "Guide", "source": "guide.pdf"}) for d in reversed(D)]       # one document in two pieces, the search finds only the first
    assert eos.load_documents(whole)["complete"]; r = eos.check_context(Q, whole[:1]); print(r["text"], [d.metadata for d in r["documents"]])
    assert not r["enough"] and any("10 to 14 days" in d.page_content for d in r["documents"]), r


def test_rag():
    s = eos_rag(store, llm, eos).invoke({"question": Q}); print(s["output"]); assert s["eos"]["deliverable"] and "10 to 14" in s["output"]
    s = eos_rag(store, llm, eos, prompt=WRONG).invoke({"question": Q}); print(s["output"]); assert "60" in s["answer"] and s["eos"]["rewritten"] and s["eos"]["deliverable"] and "60 days" not in s["eos"]["text"]


async def test_rag_async():
    s = await eos_rag(store, llm, eos, prompt=WRONG).ainvoke({"question": Q}); assert s["eos"]["rewritten"] and s["eos"]["deliverable"]


def parsed(m):
    """The test server has no parser of tool calls: the model writes them as text, here they become tool calls."""
    calls = [json.loads(x) for x in re.findall(r"(?s)<tool_call>(.*?)</tool_call>", m.text)]
    return m.model_copy(update={"content": "", "tool_calls": [{"name": c["name"], "args": c["arguments"], "id": f"c{i}", "type": "tool_call"} for i, c in enumerate(calls)]}) if calls else m


@wrap_model_call
def tool_calls_from_text(request, handler):
    r = handler(request.override(tool_choice="none")); return ModelResponse(result=[parsed(m) for m in r.result])


@pytest.mark.parametrize("prompt, rewritten", [("Answer from the search results, in one sentence.", False), ("After the search write exactly this sentence and nothing else: " + F, True)])
def test_agent(prompt, rewritten):
    search = create_retriever_tool(store, "search", "Search the leaflets.", response_format="content_and_artifact")
    a = create_agent(llm, [search], system_prompt=prompt, middleware=[EOSMiddleware(eos), tool_calls_from_text])
    out, last = [], None
    for mode, x in a.stream({"messages": [("human", Q)]}, stream_mode=["messages", "values"]):
        if mode == "messages" and isinstance(x[0], AIMessage) and x[0].text: out.append(x[0].text)
        if mode == "values": last = x
    print(last["messages"][-1].text); assert last["eos"]["deliverable"] and "10 to 14" in last["messages"][-1].text and bool(last["eos"].get("rewritten")) == rewritten
    assert out == [last["messages"][-1].text]                                       # the draft never appears in the stream


def test_tools_from_the_model():
    t = {x.name: x for x in eos_tools(eos)}["verify_answer"]
    c = parsed(llm.bind_tools([t], tool_choice="none").invoke(f"Call the tool to verify this answer.\nQuestion: {Q}\nAnswer: {F}\nDocument Leaflet: {D[0].page_content}")).tool_calls[0]
    m = t.invoke(c); print(m.content); assert m.artifact["verified"] and not m.artifact["deliverable"]


def test_second_question():
    """The report of the first answer is in the history: the model must not copy it, and the second answer is checked too."""
    search = create_retriever_tool(store, "search", "Search the leaflets.", response_format="content_and_artifact")
    a = create_agent(llm, [search], system_prompt="Search before every answer. Answer in one sentence.", middleware=[EOSMiddleware(eos), tool_calls_from_text], checkpointer=InMemorySaver())
    for q in (Q, "And at what temperature do I keep the tablets?", "How long is the treatment, again?"):
        s = a.invoke({"messages": [("human", q)]}, {"configurable": {"thread_id": "1"}}); print("ANSWER", s["eos"]["answer"]); assert s["eos"]["deliverable"] and "EOS" not in s["eos"]["answer"]
