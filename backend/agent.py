"""
agent.py — Modul inti LangGraph Agent untuk Chatbot Moderasi Agama.

Flow:
  1. Pengguna mengirim pesan.
  2. Node 'classify' memeriksa apakah pertanyaan terkait moderasi agama.
  3. Jika ya → Node 'rag_answer' mencari di dokumen dan menjawab.
  4. Jika tidak → Node 'general_answer' menjawab secara umum.
  5. Jika pertanyaan tidak pantas → Node 'refuse' menolak dengan sopan.
"""

import os
from typing import TypedDict, Literal, Annotated
from operator import add

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from backend.rag_setup import get_retriever

load_dotenv()

# ──────────────────────────────────────────────
# State
# ──────────────────────────────────────────────

class AgentState(TypedDict):
    messages: list
    question: str
    intent: str
    context: str
    answer: str

# ──────────────────────────────────────────────
# LLM Instance
# ──────────────────────────────────────────────

def get_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )

# ──────────────────────────────────────────────
# System Prompts
# ──────────────────────────────────────────────

SYSTEM_PROMPT = """Kamu adalah "Asisten Moderasi Beragama", sebuah chatbot cerdas yang ahli dalam topik moderasi beragama di Indonesia.

Prinsip utamamu:
- Mengedepankan nilai-nilai toleransi, saling menghormati, dan kerukunan antar umat beragama.
- Memberikan informasi yang akurat, netral, dan tidak memihak satu agama tertentu.
- Mendorong pemahaman dan dialog antar-iman yang sehat.
- Menggunakan Bahasa Indonesia yang baik, sopan, dan mudah dipahami.

Jika diberikan konteks dokumen, gunakan informasi tersebut untuk menjawab dengan akurat.
Jika tidak ada konteks, jawab berdasarkan pengetahuan umummu tentang moderasi beragama.
Selalu akhiri jawaban dengan pesan yang mendorong toleransi."""

CLASSIFIER_PROMPT = """Klasifikasikan pertanyaan pengguna ke dalam salah satu kategori berikut:

1. "moderasi" — Pertanyaan terkait moderasi beragama, toleransi, kerukunan umat beragama, dialog antar-iman, radikalisme, ekstremisme, atau topik keagamaan yang membahas kehidupan berdampingan.
2. "umum" — Pertanyaan umum yang tidak terkait moderasi beragama (misalnya sapaan, pertanyaan pribadi tentang chatbot, dsb).
3. "tolak" — Pertanyaan yang mengandung ujaran kebencian, provokasi SARA, atau konten yang tidak pantas.

Jawab HANYA dengan satu kata: moderasi, umum, atau tolak.

Pertanyaan: {question}"""

# ──────────────────────────────────────────────
# Nodes
# ──────────────────────────────────────────────

def classify_node(state: AgentState) -> AgentState:
    """Mengklasifikasikan niat pengguna."""
    llm = get_llm()
    question = state["question"]

    prompt = ChatPromptTemplate.from_template(CLASSIFIER_PROMPT)
    chain = prompt | llm

    result = chain.invoke({"question": question})
    intent = result.content.strip().lower()

    # Normalisasi intent
    if "moderasi" in intent:
        intent = "moderasi"
    elif "tolak" in intent:
        intent = "tolak"
    else:
        intent = "umum"

    return {**state, "intent": intent}


def rag_answer_node(state: AgentState) -> AgentState:
    """Menjawab dengan konteks dari dokumen RAG."""
    llm = get_llm()
    question = state["question"]

    # Coba ambil konteks dari retriever
    retriever = get_retriever()
    context = ""
    if retriever:
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Konteks dari dokumen referensi:
---
{context if context else '(Tidak ada dokumen referensi yang dimuat. Jawab berdasarkan pengetahuan umum tentang moderasi beragama.)'}
---

Pertanyaan pengguna: {question}

Berikan jawaban yang informatif, netral, dan mendorong toleransi. Gunakan informasi dari konteks jika relevan."""),
    ]

    response = llm.invoke(messages)
    return {**state, "context": context, "answer": response.content}


def general_answer_node(state: AgentState) -> AgentState:
    """Menjawab pertanyaan umum (bukan terkait moderasi)."""
    llm = get_llm()
    question = state["question"]

    messages = [
        SystemMessage(content="""Kamu adalah Asisten Moderasi Beragama. Saat ini pengguna mengajukan pertanyaan umum. 
Jawab dengan ramah dan singkat. Jika memungkinkan, arahkan pembicaraan kembali ke topik moderasi beragama.
Gunakan Bahasa Indonesia yang baik dan sopan."""),
        HumanMessage(content=question),
    ]

    response = llm.invoke(messages)
    return {**state, "context": "", "answer": response.content}


def refuse_node(state: AgentState) -> AgentState:
    """Menolak pertanyaan yang tidak pantas dengan sopan."""
    answer = (
        "Mohon maaf, saya tidak dapat merespons pertanyaan atau pernyataan yang mengandung "
        "unsur intoleransi, ujaran kebencian, atau provokasi SARA. 🙏\n\n"
        "Sebagai Asisten Moderasi Beragama, saya di sini untuk membantu Anda memahami "
        "pentingnya toleransi dan kerukunan antar umat beragama.\n\n"
        "Silakan ajukan pertanyaan lain yang konstruktif tentang moderasi beragama. "
        "Mari bersama-sama membangun dialog yang sehat! 💚"
    )
    return {**state, "context": "", "answer": answer}

# ──────────────────────────────────────────────
# Router
# ──────────────────────────────────────────────

def route_intent(state: AgentState) -> Literal["rag_answer", "general_answer", "refuse"]:
    """Mengarahkan ke node berdasarkan intent."""
    intent = state.get("intent", "umum")
    if intent == "moderasi":
        return "rag_answer"
    elif intent == "tolak":
        return "refuse"
    else:
        return "general_answer"

# ──────────────────────────────────────────────
# Graph Builder
# ──────────────────────────────────────────────

def build_agent_graph():
    """Membangun dan mengompilasi graf LangGraph."""
    workflow = StateGraph(AgentState)

    # Tambah nodes
    workflow.add_node("classify", classify_node)
    workflow.add_node("rag_answer", rag_answer_node)
    workflow.add_node("general_answer", general_answer_node)
    workflow.add_node("refuse", refuse_node)

    # Set entry point
    workflow.set_entry_point("classify")

    # Conditional edges berdasarkan intent
    workflow.add_conditional_edges(
        "classify",
        route_intent,
        {
            "rag_answer": "rag_answer",
            "general_answer": "general_answer",
            "refuse": "refuse",
        },
    )

    # Semua node jawaban menuju END
    workflow.add_edge("rag_answer", END)
    workflow.add_edge("general_answer", END)
    workflow.add_edge("refuse", END)

    return workflow.compile()


# ──────────────────────────────────────────────
# Singleton Agent
# ──────────────────────────────────────────────

_agent = None

def get_agent():
    """Mengembalikan instance agent (singleton)."""
    global _agent
    if _agent is None:
        _agent = build_agent_graph()
    return _agent


async def chat(question: str) -> dict:
    """
    Fungsi utama untuk memproses pertanyaan pengguna.
    Mengembalikan dict berisi 'answer', 'intent', dan 'context'.
    """
    agent = get_agent()

    initial_state: AgentState = {
        "messages": [],
        "question": question,
        "intent": "",
        "context": "",
        "answer": "",
    }

    result = agent.invoke(initial_state)

    return {
        "answer": result["answer"],
        "intent": result["intent"],
        "context": result.get("context", "")[:500],  # Potong konteks untuk response
    }
