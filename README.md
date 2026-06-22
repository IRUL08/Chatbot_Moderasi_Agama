<div align="center">
  <h1>🕊️ Chatbot Moderasi Beragama</h1>
  <p><i>Asisten AI Berbasis LangGraph + Groq + RAG yang berfokus pada topik moderasi beragama, toleransi, dan kerukunan antar umat beragama di Indonesia.</i></p>

  ![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)
  ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)
  ![LangChain](https://img.shields.io/badge/LangChain-0.3-orange?style=for-the-badge)
  ![Groq](https://img.shields.io/badge/Groq-Llama_3-f39c12?style=for-the-badge)
  
  <br />
  
  <!-- Gambar UI Chatbot -->
  <img src="assets/ui_preview.png" alt="Tampilan Antarmuka Chatbot Moderasi Beragama" width="800" style="border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.2); margin-top: 20px;">
</div>

<br />

---

## 📑 Daftar Isi

- [✨ Fitur Utama](#-fitur-utama)
- [📁 Struktur Proyek](#-struktur-proyek)
- [📋 Prasyarat](#-prasyarat)
- [🚀 Cara Menjalankan](#-cara-menjalankan)
- [🔌 API Endpoints](#-api-endpoints)
- [🧪 Flow Percakapan (LangGraph)](#-flow-percakapan-langgraph)
- [📊 Monitoring dengan LangSmith](#-monitoring-dengan-langsmith)
- [🛠️ Teknologi yang Digunakan](#️-teknologi-yang-digunakan)
- [🤝 Cara Berkontribusi](#-cara-berkontribusi)
- [❓ FAQ](#-faq)
- [📝 Lisensi & Filosofi](#-lisensi--filosofi)

---

## ✨ Fitur Utama

- 🤖 **LLM Groq** — Inferensi super cepat menggunakan Llama 3
- 📚 **RAG (Retrieval-Augmented Generation)** — Menjawab secara akurat berdasarkan dokumen PDF referensi (Buku Saku Moderasi Beragama).
- 🧠 **LangGraph Agent** — Alur percakapan cerdas yang mampu mengklasifikasikan intent pengguna (moderasi, umum, atau penolakan SARA).
- 📊 **LangSmith Tracing** — Monitoring dan evaluasi performa chatbot secara *real-time* di belakang layar.
- 🌐 **Web UI Premium** — Antarmuka modern dengan *dark mode* & *glassmorphism* yang memanjakan mata.

---

## 📁 Struktur Proyek

```text
Chatbot_Moderasi_Agama/
├── assets/               # Gambar untuk dokumentasi README
│   ├── ui_preview.png
│   └── langsmith_trace.png
├── backend/
│   ├── __init__.py
│   ├── main.py           # FastAPI server
│   ├── agent.py          # LangGraph agent & logika klasifikasi
│   └── rag_setup.py      # PDF ingestion & FAISS vector store
├── frontend/
│   └── index.html        # UI chatbot premium (HTML/CSS/JS)
├── data/                 # Folder untuk meletakkan file PDF referensi
├── vectorstore/          # Database vektor FAISS (Auto-generated)
├── .env.example          # Template environment variables
├── requirements.txt      # Dependensi pustaka Python
└── README.md
```

---

## 📋 Prasyarat

Sebelum memulai, pastikan Anda telah menginstal perangkat lunak berikut di sistem Anda:
- **Python 3.10** atau lebih baru.
- **Git** (Opsional, untuk melakukan clone repository).
- Akun **Groq** untuk mendapatkan `GROQ_API_KEY` secara gratis.
- (Opsional) Akun **LangSmith** untuk keperluan *tracing* dan monitoring.

---

## 🚀 Cara Menjalankan

### 1. Clone & Setup Environment

Buka terminal dan arahkan ke folder proyek, lalu buat *virtual environment*:

```bash
cd Chatbot_Moderasi_Agama

# Buat virtual environment
python -m venv venv

# Aktifkan virtual environment (Windows)
venv\Scripts\activate
# (Untuk macOS/Linux: source venv/bin/activate)

# Install semua dependensi
pip install -r requirements.txt
```

### 2. Konfigurasi API Keys

Duplikat file template *environment*:

```bash
# Windows
copy .env.example .env
# macOS/Linux
cp .env.example .env
```

Edit file `.env` dan isi kunci API Anda:
- **`GROQ_API_KEY`** — Dapatkan secara gratis di [console.groq.com/keys](https://console.groq.com/keys)
- **`LANGCHAIN_API_KEY`** — Dapatkan di [smith.langchain.com](https://smith.langchain.com/) (Wajib jika ingin menggunakan fitur *tracing*)

### 3. Siapkan Dokumen PDF (Opsional)

Letakkan file PDF tentang pedoman moderasi beragama ke dalam folder `data/`:

```bash
# Contoh: copy buku saku moderasi beragama
copy "Buku Saku Moderasi Beragama.pdf" data/
```

Lalu jalankan proses *ingestion* agar PDF diubah menjadi vektor:

```bash
python -m backend.rag_setup
```

> **💡 Catatan:** Chatbot tetap bisa beroperasi meskipun tanpa PDF — ia akan menggunakan pengetahuan bawaan dari Llama 3 untuk menjawab.

### 4. Jalankan Server

Jalankan server *backend* FastAPI:

```bash
uvicorn backend.main:app --reload --port 8000
```

### 5. Buka di Browser

Akses aplikasi melalui browser Anda di: **[http://localhost:8000](http://localhost:8000)**

---

## 🧪 Flow Percakapan (LangGraph)

Berikut adalah visualisasi alur kecerdasan dari chatbot kami. Sistem tidak hanya membalas secara membabi-buta, melainkan berpikir dan mengklasifikasikan pertanyaan pengguna terlebih dahulu:

```mermaid
flowchart TD
    A["🧑 Pengguna Mengirim Pesan"] --> B{"🔍 Classify\n(Klasifikasi Intent)"}

    B -- "moderasi" --> C["📚 RAG Answer\nJawab dengan konteks PDF"]
    B -- "umum" --> D["💬 General Answer\nJawab pertanyaan umum"]
    B -- "tolak" --> E["🚫 Refuse\nTolak provokasi/SARA dengan sopan"]

    C --> F["✅ Balasan ke Pengguna"]
    D --> F
    E --> F

    style A fill:#00d2d3,stroke:#00d2d3,color:#0F172A,font-weight:bold
    style B fill:#ffa502,stroke:#ffa502,color:#0F172A,font-weight:bold
    style C fill:#55efc4,stroke:#55efc4,color:#0F172A,font-weight:bold
    style D fill:#a29bfe,stroke:#a29bfe,color:#0F172A,font-weight:bold
    style E fill:#fd79a8,stroke:#fd79a8,color:#0F172A,font-weight:bold
    style F fill:#00d2d3,stroke:#00d2d3,color:#0F172A,font-weight:bold
```

---

## 📊 Monitoring dengan LangSmith

Jika `LANGCHAIN_API_KEY` sudah dikonfigurasi, setiap percakapan akan otomatis ter-*trace* di dashboard LangSmith. 

<div align="center">
  <!-- Gambar LangSmith Tracing -->
  <img src="assets/langsmith_trace.png" alt="Dashboard Tracing LangSmith" width="800" style="border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.2); margin: 10px 0;">
</div>

Melalui *dashboard* ini, pengembang dapat memantau:
- ⏱️ **Waktu eksekusi (Latency):** Memastikan Groq merespons dalam hitungan milidetik.
- 📥 **Input/Output AI:** Melihat *prompt* asli yang disuntikkan ke otak LLM.
- 📄 **Retrieval Accuracy:** Memeriksa teks referensi mana yang ditarik dari dokumen PDF.
- 🪙 **Token Usage:** Memantau konsumsi token untuk efisiensi.

---

## 🛠️ Teknologi yang Digunakan

| Komponen | Teknologi Pilihan |
|---|---|
| **LLM Engine** | Groq (Llama 3.1) |
| **AI Orchestration** | LangChain + LangGraph |
| **Vector Embedding** | HuggingFace (`all-MiniLM-L6-v2`) |
| **Vector Database** | FAISS |
| **Backend API** | FastAPI + Uvicorn |
| **Frontend UI** | HTML5, CSS3 (*Glassmorphism*), Vanilla JS |
| **Observability** | LangSmith |

---

## 🔌 API Endpoints

Aplikasi ini menyediakan REST API via FastAPI. Dokumentasi interaktif Swagger UI otomatis dapat diakses di `http://localhost:8000/docs` pada saat server sedang berjalan.

### `POST /api/chat`
Endpoint utama untuk berkomunikasi dengan chatbot.
- **Request Body (JSON):**
  ```json
  {
    "message": "Apa itu toleransi beragama?"
  }
  ```
- **Response (JSON):**
  ```json
  {
    "answer": "Toleransi beragama adalah...",
    "intent": "moderasi",
    "context": "Kutipan dari dokumen referensi (jika ada)..."
  }
  ```

### `GET /api/health`
Endpoint untuk mengecek status kesehatan server backend.
- **Response (JSON):**
  ```json
  {
    "status": "ok",
    "service": "Chatbot Moderasi Agama"
  }
  ```

---

## 🤝 Cara Berkontribusi

Kami sangat terbuka dan mengapresiasi kontribusi dari siapapun guna mengembangkan proyek positif ini!

1. **Fork** repository ini.
2. Buat *branch* fitur Anda (`git checkout -b fitur-baru-keren`).
3. Lakukan *commit* pada perubahan Anda (`git commit -m 'Menambahkan fitur baru'`).
4. *Push* ke *branch* tersebut (`git push origin fitur-baru-keren`).
5. Buat **Pull Request**.

---

## ❓ FAQ (Pertanyaan yang Sering Diajukan)

**Q: Kenapa saya mendapatkan pesan error saat instalasi `requirements.txt`?**  
A: Pastikan Anda menggunakan versi Python 3.10 ke atas dan *virtual environment* sudah diaktifkan sebelum Anda menjalankan perintah `pip install`.

**Q: Apakah chatbot ini membutuhkan koneksi internet?**  
A: Ya, aplikasi ini mensyaratkan koneksi internet untuk dapat mengirim *request* dan berinteraksi dengan API Groq Llama 3.

**Q: Bisakah saya menggunakan dokumen PDF sendiri (custom)?**  
A: Tentu saja! Anda cukup menghapus file PDF lama, lalu meletakkan file PDF Anda sendiri di folder `data/` dan jalankan ulang perintah `python -m backend.rag_setup` untuk menghasilkan vektor yang baru.

---

## 📝 Lisensi & Filosofi

Proyek ini dibangun sebagai dedikasi untuk keperluan edukasi dan penyebaran nilai-nilai toleransi beragama di Indonesia.

> *"Moderasi beragama bukan berarti setengah-setengah dalam beragama, melainkan beragama dengan bijaksana."* 🕊️

