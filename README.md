# ⚖️ German Federal Law AI Search

A legal search engine that uses **Bi-Encoders** for finding results based on meaning, **Cross-Encoders** for re-sorting the results to ensure the highest accuracy, and **Llama-3.3-70b-versatile (via Groq)** for text translation. More details can be read in the document in **docs** above.

## ⚠️ Disclaimer
This AI is a search tool, not a lawyer. It is designed to find relevant German statutes. Because legal translation is complex, the English version may contain inaccuracies. Always refer to the official German text (provided via the link on each result) for legal certainty.

## 🛠️ Prerequisites

Before you begin, ensure you have the following installed:

* **Python 3.10+**
* **Docker Desktop** (for the database)
* **NVIDIA GPU (RTX 30-series or 40-series)** with latest drivers installed.
* **Conda or venv** (recommended for environment isolation)

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SiToanNguyen/ai-law.git
cd ai-law
```

### 2. Configure Environment Variables
* Copy `.env.example` to a new file named `.env`.
* Generate a new Django Secret Key by running:
```bash
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```
* Copy the output and paste it into your `.env` file: `DJANGO_SECRET_KEY=django-your_secret_key_here`
* Set a secure `DB_PASSWORD`.
* Paste your `GROQ_API_KEY` (Get a free API key at [console.groq.com](https://console.groq.com/)).

### 3. Start the Database (Docker)

This project uses `pgvector` for semantic search. Docker handles the installation of this extension automatically.

```bash
docker-compose up -d
```

#### 🛠️ Troubleshooting: Port 5432 in Use
If Docker fails with `port is already allocated`, a local Postgres service is likely blocking it. Change your project's external port:
* In `docker-compose.yml`: Change `5432:5432` to `5433:5432`.
* In `.env`: Set `DB_PORT=5433`.

### 4. Setup Python Environment

It is recommended to use a virtual environment to avoid library conflicts.

```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

---

## 🧠 Model & Database Initialization

### 1. Database Migrations

```bash
python manage.py migrate
```

### 2. Load Legal Data

```bash
python manage.py refresh_laws
```

### 3. GPU Verification

When you start the server, the console will log whether it has detected your NVIDIA card:

```bash
python manage.py runserver
```

Look for the message: `--- System Boot: Using NVIDIA GeForce RTX for Legal AI ---`. If it says `CPU`, ensure your PyTorch installation matches your CUDA version.

---

### Non-NVIDIA Hardware Setup
If you are not using an NVIDIA GPU, the system will default to **CPU**, which is slower. To enable hardware acceleration:

* **AMD (Windows):** Install `torch-directml` and follow the [DirectML Guide](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-pytorch-windows).
* **AMD (Linux):** Install the ROCm version of PyTorch from [pytorch.org](https://pytorch.org/).
* **Apple Silicon (M1/M2/M3):** The code will automatically use **MPS** acceleration.
* **Intel Arc:** Ensure you have `intel-extension-for-pytorch` installed.

---

## 📖 How it Works

This project implements a **Hybrid Search Pipeline**:

1. **Lexical Search:** Matches specific keywords and section numbers using Postgres Full-Text Search.
2. **Semantic Search:** Uses `paraphrase-multilingual-MiniLM-L12-v2` to find laws by "meaning" even if keywords don't match.
3. **Reranking:** The top 150 results are passed through a `BGE Cross-Encoder` (running on your GPU) to ensure the most relevant law is #1.
4. **Context-Aware Translation:** Long laws (like § 6 StVG) are chunked by paragraph `(1), (2), (3)` and translated via Groq to maintain legal fidelity and numbering.

---

## ⚠️ Hardware Note

The **Cross-Encoder** is computationally heavy. NVIDIA GPU is recommended. For the best experience, ensure your system is utilizing **CUDA**.

---

## Contributing

This project is for viewing only.  
If you'd like to make changes, feel free to clone the repository and modify it as you wish.

---

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License**.  
You are free to use, share, and modify the code, but **not for commercial purposes**.  
See the [LICENSE](LICENSE) file for more details.
