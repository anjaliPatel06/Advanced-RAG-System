import os
import groq
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from retriever import get_relevant_docs
from memory import (
    get_short_memory,
    update_short_memory,
    store_long_term,
    get_long_term
)
from utils import (
    optimize_context,
    rewrite_query,
    check_failure,
    extract_docs_from_ranked,
    detect_query_intent
)
from ranker import get_top_score

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
FALLBACK_MODELS = list(dict.fromkeys([
    DEFAULT_MODEL,
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]))


def create_llm(model_name):
    """Create a ChatGroq client configured for the given model."""
    kwargs = {
        "model": model_name,
        "api_key": os.getenv("GROQ_API_KEY"),
        "streaming": True,
    }
    if model_name.startswith(("openai/gpt-oss", "qwen/")):
        kwargs["reasoning_format"] = "hidden"
        kwargs["reasoning_effort"] = "low"
    return ChatGroq(**kwargs)


ACTIVE_MODEL = DEFAULT_MODEL
llm = create_llm(ACTIVE_MODEL)

GREETINGS = {"hi", "hello", "hey", "hii", "helo", "hiya", "yo"}


def is_greeting(query):
    tokens = set(query.lower().strip().split())
    return bool(tokens & GREETINGS) and len(tokens) <= 3


def build_prompt(query, full_context, intent):
    """
    IMPROVED: Intent-aware prompt construction.
    How-to queries get step-format instruction; comparison gets table hint.
    Hallucination guard is always present.
    """
    intent_instruction = {
        "how_to": "If the answer involves steps, list them clearly and in order.",
        "definition": "Give a clear, concise definition using only the context provided.",
        "comparison": "If comparing, highlight key differences from the context only.",
        "error": "Focus on the error cause and fix as described in the context.",
        "general": "Answer concisely and directly."
    }.get(intent, "Answer concisely and directly.")

    return f"""You are a precise AI assistant for Crawl4AI documentation.

STRICT RULES:
1. Answer ONLY using the provided context below. Never use outside knowledge.
2. If the context does not contain the answer, respond EXACTLY: "I don't have enough information to answer this based on the available documentation."
3. Do NOT suggest users "refer to documentation" — you ARE the documentation assistant.
4. Do NOT fabricate function names, parameters, or examples not present in the context.
5. {intent_instruction}
6. Cite the relevant section or concept when possible.

Context:
{full_context}

Question: {query}

Answer:"""


def _rewrite_with_fallback(query):
    """Rewrite query, falling back across candidate Groq models on NotFoundError."""
    global llm, ACTIVE_MODEL
    candidates = [ACTIVE_MODEL] + [m for m in FALLBACK_MODELS if m != ACTIVE_MODEL]
    for model_name in candidates:
        candidate_llm = llm if model_name == ACTIVE_MODEL else create_llm(model_name)
        try:
            rewritten = rewrite_query(query, candidate_llm)
            if model_name != ACTIVE_MODEL:
                llm = candidate_llm
                ACTIVE_MODEL = model_name
                print(f"[Model Fallback] Switched to {ACTIVE_MODEL}")
            return rewritten
        except groq.NotFoundError as e:
            print(f"[Model Fallback] {model_name} unavailable: {e}")
            continue
        except Exception as e:
            print(f"[Query Rewrite] Failed ({e}), using original query")
            return query
    return query


def _stream_with_fallback(prompt):
    """Stream completion tokens, falling back across candidate Groq models on NotFoundError."""
    global llm, ACTIVE_MODEL
    candidates = [ACTIVE_MODEL] + [m for m in FALLBACK_MODELS if m != ACTIVE_MODEL]
    last_error = None

    for model_name in candidates:
        candidate_llm = llm if model_name == ACTIVE_MODEL else create_llm(model_name)
        try:
            for chunk in candidate_llm.stream(prompt):
                token = chunk.content or ""
                if token:
                    yield token
            if model_name != ACTIVE_MODEL:
                llm = candidate_llm
                ACTIVE_MODEL = model_name
                print(f"[Model Fallback] Switched to {ACTIVE_MODEL}")
            return
        except groq.NotFoundError as e:
            print(f"[Model Fallback] {model_name} unavailable: {e}")
            last_error = e
            continue

    if last_error is not None:
        raise last_error


def rag_pipeline(query):
    """
    Main RAG pipeline with:
    - Greeting shortcut
    - Query rewriting
    - Hybrid retrieval + reranking
    - Confidence-gated failure detection
    - Intent-aware prompting
    - Memory read + write
    - Streaming output
    """
    query = query.strip()

    if is_greeting(query):
        yield "Hello! I'm your Crawl4AI documentation assistant. Ask me anything about installation, crawling, extraction, or the API!"
        return

    # Step 1: Rewrite query for better retrieval
    rewritten = _rewrite_with_fallback(query)
    print(f"\n[Query Rewrite] {query!r} → {rewritten!r}")

    # Step 2: Short-term memory
    short_memory = get_short_memory()

    # Step 3: Long-term memory (past relevant answers)
    long_memory_docs = get_long_term(rewritten)
    long_memory_text = "\n".join([d.page_content for d in long_memory_docs])

    # Step 4: Hybrid retrieval → reranked (score, doc) tuples
    ranked_docs = get_relevant_docs(rewritten)

    # Step 5: Confidence-gated failure check
    if check_failure(ranked_docs):
        top = get_top_score(ranked_docs)
        print(f"[Failure] Top reranker score: {top:.3f} — below confidence threshold")
        yield "I don't have enough information to answer this based on the available documentation."
        return

    # Step 6: Unwrap docs and optimize context
    plain_docs = extract_docs_from_ranked(ranked_docs)
    context = optimize_context(plain_docs, short_memory)

    # Append long-term memory if available
    if long_memory_text.strip():
        context += f"\n\n[Past Relevant Answers]\n{long_memory_text}"

    # Step 7: Detect intent for prompt shaping
    intent = detect_query_intent(query)

    # Step 8: Build prompt and stream
    prompt = build_prompt(query, context, intent)

    print(f"\n--- CONTEXT PREVIEW ---\n{context[:800]}\n-----------------------\n")

    full_answer = ""
    for token in _stream_with_fallback(prompt):
        full_answer += token
        yield token

    # Step 9: Update memories
    update_short_memory(query, full_answer)
    if is_useful_answer(full_answer):
        store_long_term(query, full_answer)


def is_useful_answer(answer):
    if not answer or len(answer.strip()) < 30:
        return False
    bad = ["not enough information", "i don't have", "i cannot", "refer to"]
    return not any(p in answer.lower() for p in bad)


if __name__ == "__main__":
    while True:
        q = input("\nAsk: ").strip()
        if not q:
            continue
        print("\nAnswer: ", end="")
        for token in rag_pipeline(q):
            print(token, end="", flush=True)
        print()