<p align="center">
  <a href="https://www.geodesia.ai"><img src="https://raw.githubusercontent.com/geodesia-ai/geodesia-eos-langchain/main/assets/banner.png" alt="Geodesia EOS for LangChain and LangGraph: every sentence of an AI answer, checked against your documents" width="100%"></a>
</p>

<p align="center">
  <a href="https://www.geodesia.ai"><img src="https://img.shields.io/badge/website-www.geodesia.ai-0b1b3a?style=for-the-badge" alt="www.geodesia.ai"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/plugin_licence-Apache_2.0-e8b756?style=for-the-badge" alt="Apache 2.0"></a>
</p>

## What is Geodesia EOS?

**EOS, the Epistemic Operating System**, is self-hosted software that stands between your AI assistant and its user. An assistant can sound sure and be wrong: a value taken from a similar product, a rule from the wrong article, a fact that is not in your documents at all. EOS checks the answer before anyone relies on it.

| Step | What EOS does |
|---|---|
| Before the answer | Says whether the passages found are enough, and what to search for |
| After the answer | Judges every sentence: **supported**, **contradicted** or **not in your documents**, with the source |
| When something is wrong | Has the answer rewritten, then checks it again |
| For the record | Can keep a signed receipt of each check |

It works with any language model and runs on your own server, so your documents stay with you. This repository is the **LangChain and LangGraph** integration. It needs a running EOS service.

**Learn more at [www.geodesia.ai](https://www.geodesia.ai).**

---

# Geodesia EOS for LangChain and LangGraph

Every sentence of an AI answer is checked against your documents by Geodesia EOS. When a sentence does not hold, it is stopped or rewritten once.

All judgements come from your EOS service (Epistemic Operating System). This package only connects LangChain to it: it contains no model and no judgement of its own, and it does not write the answers: your model does.

## Requirements

- A running EOS service (tested with 1.11) and its key.
- Python 3.11 or newer, LangChain 1.7 or newer, LangGraph 1.3.2 or newer.

## Install

The package is not on PyPI. Build it from this folder and install it:

    pip install build && python -m build
    pip install dist/langchain_geodesia_eos-0.1.0-py3-none-any.whl

## Your retriever and your model, with EOS around them

```python
from langchain_geodesia_eos import GeodesiaEOS, eos_rag

eos = GeodesiaEOS()                                # EOS_URL and EOS_API_KEY from the environment
eos.load_documents(documents)                      # optional: the EOS graph, for more context and better checks
state = eos_rag(retriever, llm, eos).invoke({"question": "How long is the treatment?"})
print(state["output"])                             # the text to show
state["eos"]["deliverable"]                        # True only if EOS accepts the whole answer
```

It searches, checks the context (adding passages from the EOS graph when something is missing), answers, verifies, rewrites once what does not hold. Complete example: [examples/rag.py](examples/rag.py).

## The pieces

**The check alone**, as a Runnable:

```python
result = EOSVerifier(eos, llm).invoke({"question": q, "answer": a, "documents": docs})    # without llm nothing is rewritten
```

**An agent.** The middleware checks every final answer of `create_agent` against what the tools returned, before the answer reaches the state or the stream:

```python
search = create_retriever_tool(retriever, "search", "Search the manuals.", response_format="content_and_artifact")
agent = create_agent(model, [search], middleware=[EOSMiddleware(eos)])      # put it first in the list
agent.invoke({"messages": [("human", q)]})["eos"]["action"]
```

With `content_and_artifact` EOS receives the documents with their titles. Other tools count too, as plain text; `EOSMiddleware(eos, tools=["search"])` chooses which ones are sources. `rewrite=False` turns the rewrite off.

**Your own graph.** Two nodes on the keys `question`, `documents`, `answer`, and the routing on the action:

```python
g = StateGraph(EOSState)
g.add_node("context", context_node(eos))           # before the model: updates documents, writes context
g.add_node("verify", verify_node(eos))             # after the model: writes eos and output
g.add_conditional_edges("verify", route_on_action({"ACCEPT": END, "REGENERATE": "rewrite", "RETRIEVE": "search"}, otherwise="person"))
```

`FLAG` is the key for an answer accepted with a flag. After `max_rounds` repairs (default 1) everything but `ACCEPT` goes to `otherwise`. `context_node` starts the count again; without it, pass `rounds: 0` with every new question.

**Tools for an agent:** `eos_tools(eos)` gives `check_context`, `verify_answer`, `correct_prompt`, `memory_and_receipts`, `eos_status`. A model can forget to call a tool: when every answer must be checked, use the middleware. `load=True` adds `load_documents`.

**The functions**, each with an async twin (`averify`, `acheck_context`, ...):

| Function | What it does |
|---|---|
| `check_context(question, documents)` | Before the answer: enough or not, what is missing, suggested searches, hidden instructions. `documents` = the clean context for your model, with the passages from the graph; `removed` = what EOS took out, and why |
| `verify(question, answer, documents)` | Every sentence with outcome and source, action, text to show, report |
| `correct_prompt(prompt_template, documents, answer)` | A corrected prompt. The template holds `[[CONTEXT]]` exactly once |
| `memory(what)`, `receipt(evaluation_id)` | `conflicts`, `proposals`, `history`, `to_review`; the signed receipt |
| `status()` | Is EOS ready, and what is switched on |
| `load_documents(documents)` | Loads documents into the EOS graph. For many documents use `eos.with_options(timeout=600)` |

Loading takes all the pieces of each document, in reading order. EOS knows a document by `source` in the metadata, or by `title`: use the same names when you load and when you check.

## Options

| Option | Name in the other plugins | Default | Meaning |
|---|---|---|---|
| `url` | EOS address | `EOS_URL` | For example `http://192.168.1.20:8791` |
| `api_key` | EOS key | `EOS_API_KEY` | Text or `SecretStr` |
| `application` | EOS application name | `langchain` | Keeps the memory of different applications apart. Lowercase letters, digits, `.`, `_`, `-`; any other name becomes `default` |
| `eos` | EOS – Epistemic Operating System | on | Off = EOS is not called and nothing is checked |
| `think_deeper` | Think deeper | off | The same model also reads again the article or section that a sentence names. Slower and stricter: it can also stop true sentences |
| `online_check` | Online check | off | A second look on the web, after the check on your documents. Your EOS administrator must have switched it on. It never changes the check on your documents |
| `as_of` | Evaluate as of (YYYY-MM-DD) | today | Only versions in force on this day count. A date written in another way gives `NOT_VERIFIED` |
| `show_report` | Show the report | on | Adds the report under the answer |
| `timeout` | | 100 | Seconds for one check, waiting included. EOS busy: the package waits and tries again inside this time |

For one request: `eos.with_options(think_deeper=True)`.

## True, but for another case

With EOS on, every accepted sentence is read once more together with the question. A sentence that the document does say, but about another product, patient, rule or condition, is shown as not verified, and the report says what it holds for when EOS can tell. This reading needs EOS 1.8 or newer. It can also stop a few true sentences: in our own small test, labelled by an AI, EOS accepted 83 true sentences out of 89 without it and 78 with it, while the sentences about another case that got through went from 15 to 5 out of 34.

## What EOS says beside the outcome

With a recent EOS the report also says:
- **The answer does not cover the whole question:** you asked two things and the answer has only one. It is not delivered as verified, and the part without an answer is named.
- **⚠️ The source adds…:** the sentence is right, but the source has an exception that the answer does not mention.
- **💡 The document gives…:** the value that the document has instead of the wrong one. It is a suggestion to check, not a verification.
- **A check that your rules require could not run:** the answer is not delivered as verified.
- **🔒 Not sent online:** the online check found private data (an e-mail address, a phone number, a key, a term on your list) and kept the sentence inside.

An older EOS does not say these things, and everything else works as before.

## The clean context

Before the model reads them, EOS takes out of the passages found those that are **repeated** or carry **hidden instructions**, and says which and why in `removed`. It happens in `check_context`, in `context_node`, in `eos_rag` and, for the Documents returned by the tools of an agent, in `EOSMiddleware` (`clean_context=False` turns it off there). `EOSVerifier` alone checks only the answer.

- EOS decides, not the plugin. It needs EOS 1.12 or later: with an earlier one, or if EOS does not reply, nothing is taken out and `context_cleaned` is false.
- Passages that are off topic stay. Taking them out did not make the answers better in our test: out of 400 questions 19 answers got better and 24 got worse, read blind by an AI.
- A passage on the same subject but about another case (for example the dose for children when the question is about adults) counts as on topic. The check of the answer looks at that.

## Outcomes

| `action` | Meaning |
|---|---|
| `ACCEPT` | Supported by the sources. If `deliverable` is false, EOS accepted it with a flag: use it with caution |
| `RETRIEVE` | Information is missing: search again |
| `REGENERATE` | Part of the answer does not hold: rewrite it |
| `VERIFY` | Verify it before using it |
| `REVIEW` | A person needs to check it |
| `ABSTAIN` | With these sources it is better not to answer |
| `NOT_VERIFIED` | EOS gave no judgement: it did not reply, the key is wrong, the date is not valid, there are no documents, or more than 64 passages |
| `OFF` | EOS was switched off: nobody checked the answer |

**Treat an answer as verified only when `deliverable` is true.** `verified` means that EOS gave a judgement, not that the answer is right.
When `deliverable` is false the text to show is the part the sources support, or a refusal. With `NOT_VERIFIED` it is the draft with a warning in front.

In the report each sentence is 🟢 confirmed, 🔴 wrong, not in the documents found or stopped, or 🟠 not confirmed.

## What leaves your network

This package calls only your EOS address, and your chat model for the rewrite. No telemetry.

- **To EOS:** the question, the passages with title, file name and dates, the answer. EOS updates its memory and stores a receipt. Loading documents sends their full text, which EOS keeps.
- **Online check, only if you turn it on:** EOS sends to the web the sentences, the references and search words made from them. Your documents are not sent. The report lists what was sent.
- The key is never written in logs, errors, reports or `repr`.
- If you use LangSmith tracing, questions, documents and answers go there: it is a setting of LangChain, off by default.

## Tables and scans: the original file

In a passage of plain text a table loses its rows and columns. With the original file EOS reads headings, pages and tables cell by cell, and reads scanned pages with text recognition (OCR) on its own machine. EOS does not keep the file.

`eos.load_documents(pieces, originals={"manual.pdf": "/data/manual.pdf"})`. The name must be the file name or the title of the pieces; the file can be a path or bytes. In the answer, `structures` says what EOS read and `without_original` why a file was not used.

- It needs EOS 1.14 or later. With an older EOS, or a file it cannot use, the text is loaded alone, as before.
- **PDF, HTML and Markdown**, up to 11 MB and 2,000 passages for each document. Word and Excel files are not read: export them to PDF.
- What EOS cannot read with certainty is marked as not readable and never used to confirm a sentence.
- **Scans can still be misread.** On 44 scanned pages of public documents, the wrong numbers taken as certain were 0 in about 2,150 at 200 dpi, 3 in about 2,120 at 150 dpi and 11 in about 1,810 at 110 dpi. Between 5% and 19% of the numbers were not read. Below 140 dpi EOS says that the scan is coarse. In a scanned table without lines, rows can be misaligned.
- A scanned page takes 3 to 15 seconds, depending on the machine. After 4 minutes the remaining pages are left unread, and EOS says how many.

## Limits

- **EOS can be wrong.** Keep a person in charge of decisions that matter. If a document is wrong, an answer that repeats it can be confirmed.
- If EOS does not reply, the result is `NOT_VERIFIED`, never "verified".
- At most 64 passages for each check, 200,000 characters each and 1,500,000 in total.
- The answer appears after the check, not word by word.
- The report names the source of a sentence only when EOS returns it.
- Reports are in English.
- `EOSMiddleware` and `eos_rag` keep the draft out of `stream_mode="messages"`. `astream_events` and tracing still see it.
- With the report on, the report stays in the messages of the agent. Use `show_report=False` and read `state["eos"]["report"]` to keep it out.
- Structured output of an agent is not checked: `state["eos"]["action"]` is `NOT_VERIFIED`.
- When the agent answers without using any tool, there are no documents and the answer is `NOT_VERIFIED`. If a tool ran for an earlier question, those documents are used.

Tested versions and what was not tested: [TESTS.md](TESTS.md). Differences from the Dify plugin: [PARITY.md](PARITY.md).

Licence: **Apache 2.0**, see [LICENSE](LICENSE). It covers this integration only: the Geodesia EOS service it connects to is a commercial product, see [www.geodesia.ai](https://www.geodesia.ai).
