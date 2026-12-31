"""The settings, the six functions of EOS on LangChain Documents, and the verifier as a Runnable."""
import asyncio
import contextvars
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ._eos_client import EosClient, stays, text_of


def passages(documents):
    """LangChain Documents (or plain texts, or dicts with a text) -> the passages the EOS client reads."""
    if isinstance(documents, (str, dict, Document)): documents = [documents]
    return [{"text": d.page_content, "metadata": d.metadata} if isinstance(d, Document) else {"text": d} if isinstance(d, str) else d for d in documents or []]


_THREADS = ThreadPoolExecutor(32, thread_name_prefix="geodesia-eos")               # not the common threads of asyncio: a model without async code needs those while EOS waits for it


async def in_thread(f, *a, **k):
    """Runs a function that waits for EOS without blocking the event loop."""
    return await asyncio.get_running_loop().run_in_executor(_THREADS, partial(contextvars.copy_context().run, f, *a, **k))


def without_thinking(answer):
    """The answer as text, without the <think> block that some local models write."""
    return re.sub(r"(?s)<think>.*?</think>", "", text_of(answer)).strip()


class GeodesiaEOS:
    """EOS and its options. Every function has an async twin with the prefix "a".

    url: EOS address (default: EOS_URL). api_key: EOS key, text or SecretStr (default: EOS_API_KEY).
    application: EOS application name, keeps the memory of different applications apart.
    eos: "EOS – Epistemic Operating System". Off = EOS is not called and nothing is checked.
    think_deeper: the same model also reads again the article or section that a sentence names. Slower and stricter.
    online_check: a second look on the web, after the check on your documents. Your documents are not sent.
    as_of: evaluate as of this day, YYYY-MM-DD (default: today). show_report: adds the report under the answer.
    timeout: seconds for one check, waiting included."""

    def __init__(self, url=None, api_key=None, application="langchain", *, eos=True, think_deeper=False, online_check=False, as_of="", show_report=True, timeout=100):
        self._options = {"url": url, "api_key": api_key, "application": application, "eos": eos, "think_deeper": think_deeper, "online_check": online_check, "as_of": as_of, "show_report": show_report, "timeout": timeout}
        self.on, self.as_of, self.show_report = bool(eos), as_of, show_report
        self._client = EosClient(url, api_key, application, timeout, "off" if not eos else "think_deeper" if think_deeper else "on", online_check, client="langchain")

    def __repr__(self): return "Geodesia" + repr(self._client)                       # never the key

    def with_options(self, **options):
        """A copy with other options, for example with_options(think_deeper=True) for one request."""
        return GeodesiaEOS(**{**self._options, **options})

    def check_context(self, question, documents, as_of="", searches=True):
        """Check the context, before the answer -> dict: enough, action, missing, searches, hidden_instructions, text, error,
        and documents, the ones to give to the model: your documents without those EOS took out, then the passages it added from the graph.
        removed: what EOS took out (title, text, reason: duplicate, hidden_instruction).
        searches=False: EOS does not write new searches. They are written when the passages are not enough, and take longer than all the rest."""
        mine = [documents] if isinstance(documents, (str, dict, Document)) else list(documents or [])
        r = self._client.check_context(question, passages(mine) if self.on else [], as_of or self.as_of, searches)
        mine = [d for d, p in zip(mine, passages(mine)) if stays(p, r)]
        added = r["documents"][-r["added_from_graph"]:] if r["added_from_graph"] else []
        return {**r, "documents": mine + [Document(page_content=x["text"], metadata={"title": x["title"], "source": x["source"]["id"], "added_by": "EOS graph"}) for x in added]}

    def verify(self, question, answer, documents, as_of="", rewrite=None):
        """Verify the answer -> dict: action, deliverable, verified (EOS gave a judgement), sentences, text (what to show), report (Markdown),
        output (text, with the report under it if show_report is on), evaluation_id, receipt_id.
        rewrite: function prompt -> text, called at most once and only when a sentence does not hold."""
        v = self._client.check_answer(question, without_thinking(answer), passages(documents), as_of or self.as_of, rewrite=rewrite)
        return {**v, "output": v["text"] + (f"\n\n---\n\n{v['report']}" if self.show_report else "")}

    def correct_prompt(self, prompt_template, documents, answer):
        """Correct the prompt. prompt_template holds [[CONTEXT]] (or {{CONTEXT}}) exactly once -> dict: text, modified, verified, error, message."""
        return self._client.correct_prompt(prompt_template, passages(documents), without_thinking(answer))

    def load_documents(self, documents, originals=None):
        """Load documents into the EOS graph: all the pieces of each document, in reading order, with "source" or "title" in the metadata.
        originals: {file name or title: path or bytes} of the PDF, HTML or Markdown files; EOS 1.14+ reads headings, pages and tables from them and does not keep them."""
        return self._client.load_documents(passages(documents), originals)

    def memory(self, what="conflicts"):
        """What EOS remembers of this application: conflicts, proposals, history or to_review."""
        return self._client.memory(what)

    def receipt(self, evaluation_id):
        """The signed receipt of an evaluation. Valid = the record has not changed, not that it is true."""
        return self._client.receipt(evaluation_id)

    def status(self):
        """EOS status: ready or not, and the modules switched on."""
        return self._client.status()

    async def acheck_context(self, *a, **k): return await in_thread(self.check_context, *a, **k)
    async def averify(self, *a, **k): return await in_thread(self.verify, *a, **k)
    async def acorrect_prompt(self, *a, **k): return await in_thread(self.correct_prompt, *a, **k)
    async def aload_documents(self, *a, **k): return await in_thread(self.load_documents, *a, **k)
    async def amemory(self, *a, **k): return await in_thread(self.memory, *a, **k)
    async def areceipt(self, *a, **k): return await in_thread(self.receipt, *a, **k)
    async def astatus(self): return await in_thread(self.status)


def rewriter(llm, config=None):
    """Your chat model as the function EOS calls for the single rewrite. Its tokens are kept out of the stream: nobody has checked them yet."""
    return llm and (lambda prompt: llm.with_config(tags=["nostream"]).invoke(prompt, config))


def arewriter(llm, config=None):
    """The same for async code: the model runs in the event loop, while EOS is waited for in a thread."""
    loop = asyncio.get_running_loop()
    return llm and (lambda prompt: asyncio.run_coroutine_threadsafe(llm.with_config(tags=["nostream"]).ainvoke(prompt, config), loop).result())


class EOSVerifier(RunnableLambda):
    """Runnable: {"question", "answer", "documents"[, "as_of"]} -> the result of GeodesiaEOS.verify.
    With llm (your chat model) the sentences that do not hold are rewritten once and checked again."""

    def __init__(self, eos, llm=None):
        def run(x, config: RunnableConfig): return eos.verify(x["question"], x["answer"], x.get("documents"), x.get("as_of", ""), rewriter(llm, config))
        async def arun(x, config: RunnableConfig): return await eos.averify(x["question"], x["answer"], x.get("documents"), x.get("as_of", ""), arewriter(llm, config))
        super().__init__(run, afunc=arun, name="EOSVerifier")
