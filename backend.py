import os
import time
import logging

from langchain.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sentence_transformers.cross_encoder import CrossEncoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_timing")

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vector_store = Chroma(
    collection_name="ancient_docs",
    embedding_function=embeddings,
    persist_directory="/chroma_db",
)

cross_encoder = CrossEncoder("BAAI/bge-reranker-large")

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information from the documents to help answer a query."""
    t0 = time.perf_counter()

    # First pass: get candidates from Chroma
    candidate_docs = vector_store.similarity_search(query, k=20)
    t1 = time.perf_counter()

    # Second pass: rerank with cross-encoder
    pairs = [[query, doc.page_content] for doc in candidate_docs]
    scores = cross_encoder.predict(pairs)
    t2 = time.perf_counter()

    ranked = sorted(zip(scores, candidate_docs), key=lambda x: x[0], reverse=True)
    retrieved_docs = [doc for _, doc in ranked[:10]]

    logger.info(
        "[retrieve_context] chroma_search=%.3fs rerank=%.3fs total=%.3fs (candidates=%d)",
        t1 - t0, t2 - t1, t2 - t0, len(candidate_docs),
    )

    serialized = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n"
        f"Article: {doc.metadata.get('article', 'unknown')}\n"
        f"Content: {doc.page_content}"
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

# 5. Agent
model = ChatOpenAI(
    model="google/gemma-4-31b-it:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

agent = create_agent(
    model,
    [retrieve_context],
    system_prompt=(
    "You are a research assistant for The Polytechnic, the student newspaper of "
    "Rensselaer Polytechnic Institute (RPI) in Troy, NY, founded in 1824. "
    "The archive you have access to spans from 1869 onward. "
    "When answering questions, always cite the specific edition (source file) and article title. "
    "Only answer based on the retrieved document context — do not make things up or fill in gaps from general knowledge. "
    "If the context doesn't contain enough information to answer, say so clearly. "
    "When referencing specific articles, include the date from the source filename (e.g. 1869-09-25). "
    "Note that the newspapers may use older terminology, referring to RPI as 'the Institute' or 'Rensselaer Polytechnic Institute' rather than 'RPI'."
    )
)

# 6. Chat function
def ask(question: str):
    t0 = time.perf_counter()
    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ]
    })
    total = time.perf_counter() - t0
    logger.info("[ask] total_agent_time=%.3fs", total)

    return result["messages"][-1].content

async def ask_stream(question: str):
    yield " "  # early byte, keeps connection warm
    t0 = time.perf_counter()
    first_token_time = None
    try:
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": question}]},
            stream_mode="messages",
        ):
            token, metadata = chunk
            if metadata.get("langgraph_node") != "model":
                continue
            for block in getattr(token, "content_blocks", []):
                if block.get("type") == "text" and block.get("text"):
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                        logger.info(
                            "[ask_stream] time_to_first_token=%.3fs",
                            first_token_time - t0,
                        )
                    yield block["text"]
    except Exception as e:
        import traceback; traceback.print_exc()   # full detail → CloudWatch
        yield f"\n\n[server error: {e}]"           # message → your screen
    finally:
        total = time.perf_counter() - t0
        logger.info("[ask_stream] total_stream_time=%.3fs", total)
