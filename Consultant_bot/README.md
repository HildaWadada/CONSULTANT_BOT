# 🤖 Tech Career Consultant Bot

An AI-powered career consultant built with Streamlit, LangGraph, and RAG (Retrieval-Augmented Generation). Designed exclusively for tech professionals — helping them navigate salaries, skill gaps, career paths, resumes, and upskilling plans.

---

## ✨ Features

### 🧠 AI & RAG
- Multi-model support: **OpenAI** (GPT-4o, GPT-4o-mini) and **Google** (Gemini)
- FAISS vector search with **disk caching** — loads in 5–10 seconds after first run
- RAPTOR hierarchical indexing for better long-document context
- ColBERT re-ranking for improved retrieval precision
- A/B testing across 4 retrieval strategies with performance tracking
- ChromaDB memory — remembers past conversations for personalized responses

### 🛠️ Career Tools (LangGraph Agent)
| Tool | Description |
|------|-------------|
| `calculate_salary_range` | Salary estimates for 22 tech roles across 11 regions |
| `analyze_skill_gap` | Compares current skills to target role requirements |
| `map_career_path` | Step-by-step roadmap between tech roles |
| `score_resume_ats` | Scores resume against job description for ATS compatibility |
| `generate_learning_plan` | Week-by-week upskilling plan with free & paid resources |

### 👤 User System
- Register / login with session persistence across browser refresh
- Profile: current role, target role, skills, years of experience, location
- Cumulative stats (queries, tool calls, cost) stored in SQLite across sessions
- Conversation history saved and resumable
- GDPR-style memory deletion

### 🌍 Multi-Language
Supports **8 languages** with full UI translation and LLM response language switching:
- 🇬🇧 English · 🇫🇷 French · 🇪🇸 Spanish · 🇩🇪 German
- 🇸🇦 Arabic (RTL) · 🇨🇳 Chinese · 🇧🇷 Portuguese · 🇰🇪 Swahili

### 📚 Knowledge Base
| File | Content |
|------|---------|
| `career_pathways.pdf` | Tech career progression and transition guide |
| `salary_skills_data.pdf` | Global salary benchmarks and skills intelligence |
| `wef_jobs_report.pdf` | WEF Future of Jobs Report — fastest growing roles |
| `aws_course_catalog_2020.pdf` | AWS certification and training guide |
| `microsoft_cloud_certification_guide.pdf` | Azure and Microsoft cert roadmap |
| `resume_cover_letter_examples.pdf` | Resume writing and ATS optimization guide |
| `bls_employment_projections_2024_2034.pdf` | US Bureau of Labor Statistics projections |

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/yourname/career-consultant-bot.git
cd career-consultant-bot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up environment variables
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AIza...        # optional, only needed for Gemini
```

### 4. Run the app
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
career-consultant-bot/
│
├── app.py                          # Main Streamlit application
├── chatbot.py                      # LangGraph agent and chat logic
├── requirements.txt
│
├── tools/
│   └── career_tools.py             # 5 LangChain tools for career guidance
│
├── utils/
│   ├── auth.py                     # User auth, sessions, stats (SQLite)
│   ├── config.py                   # Environment config and rate limiting
│   ├── rag_engine.py               # FAISS + RAPTOR + ColBERT RAG pipeline
│   ├── personalization.py          # ChromaDB memory and conversation history
│   ├── model_manager.py            # Multi-provider LLM builder
│   ├── language_manager.py         # 8-language UI translations
│   ├── fine_tuning.py              # OpenAI fine-tuning manager
│   ├── ab_testing.py               # RAG strategy A/B testing
│   ├── kb_updater.py               # Knowledge base file watcher
│   └── advanced_rag.py             # ColBERT and RAPTOR implementations
│
└── knowledge_base/                 # PDF and TXT source documents
```

---

## 🎯 Supported Tech Roles

The salary database, skill gap analyzer, and career path mapper cover **22 tech roles**:

Software Engineer · Frontend Engineer · Backend Engineer · Full Stack Engineer · Data Scientist · Data Analyst · Data Engineer · ML Engineer · DevOps Engineer · Cloud Engineer · Cybersecurity Analyst · Network Engineer · Database Administrator · QA Engineer · Product Manager · UX Designer · Solutions Architect · IT Support · Systems Administrator · Tech Lead · Engineering Manager · Blockchain Developer · Mobile Developer · Embedded Systems Engineer

---

## 🌍 Salary Regions Supported

USA (San Francisco) · USA (Other) · UK · Germany · Canada · Singapore · India · Kenya · Nigeria · South Africa · UAE

---

## ⚙️ Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | Required for embeddings and GPT models | — |
| `GOOGLE_API_KEY` | Optional, for Gemini models | — |
| `MAX_TOKENS` | Max response tokens | 2048 |
| `TEMPERATURE` | LLM temperature | 0.7 |
| `CHUNK_SIZE` | RAG chunk size | 800 |
| `TOP_K_RESULTS` | Number of RAG results | 5 |

---

## 🔧 RAG Strategies (A/B Testing)

| Strategy | Description |
|----------|-------------|
| **Standard** | Basic FAISS similarity search |
| **RAPTOR** | Hierarchical tree-based retrieval for long documents |
| **Multi-Query** | Generates query variants to improve recall |
| **Hybrid** | Combines FAISS + BM25 keyword search |

Switch strategies in the sidebar under **RAG Strategy** and view performance stats per strategy.

---

## 🧪 Fine-Tuning

The app includes a built-in fine-tuning manager for OpenAI models:

1. **Generate** training data from 8 expert career Q&A examples
2. **Upload** the training file to OpenAI
3. **Start** a fine-tuning job on `gpt-4o-mini` or `gpt-3.5-turbo`
4. **Monitor** job status and retrieve the fine-tuned model ID
5. Set `OPENAI_MODEL=ft:gpt-4o-mini:...` in your `.env` to use it

---

## 📊 Session Analytics

Every session tracks:
- Total queries sent
- Tool calls made
- Estimated cost in USD
- ChromaDB memory entries
- Past conversation count

Stats persist across sessions in SQLite — they never reset to zero.

---

## 💾 Data & Privacy

- All user data stored locally in SQLite (`data/users.db`)
- Conversation memory stored locally in ChromaDB (`data/chroma_db/`)
- FAISS index cached locally (`data/faiss_cache/`)
- No data sent to third parties except the configured LLM provider API
- Users can delete all their memory from the sidebar under **Data & Privacy**

---

## 📦 Requirements

```
streamlit
langchain
langchain-openai
langchain-google-genai
langchain-community
langgraph
faiss-cpu
chromadb
openai
python-dotenv
tiktoken
pypdf
```

Full list in `requirements.txt`.

---

