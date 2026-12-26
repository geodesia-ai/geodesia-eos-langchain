"""A retriever and a chat model with EOS around them.
EOS_URL, EOS_API_KEY: your EOS. OPENAI_BASE_URL, OPENAI_API_KEY, MODEL: any OpenAI-compatible chat model. Needs langchain-openai and numpy."""
import os

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI

from langchain_geodesia_eos import GeodesiaEOS, eos_rag

docs = [Document("Knee replacement surgery\nThe recommended duration of treatment is 10 to 14 days.", metadata={"title": "Leaflet", "source": "leaflet.pdf"}),
        Document("Storage\nKeep the tablets below 30 °C, away from children.", metadata={"title": "Storage", "source": "storage.pdf"})]
store = InMemoryVectorStore.from_documents(docs, DeterministicFakeEmbedding(size=32))      # use your own store and embeddings

eos = GeodesiaEOS(application="langchain-example")
print(eos.load_documents(docs)["text"])
state = eos_rag(store.as_retriever(), ChatOpenAI(model=os.environ["MODEL"], temperature=0), eos).invoke({"question": "How long is the treatment after knee replacement surgery?"})
print(state["output"])
