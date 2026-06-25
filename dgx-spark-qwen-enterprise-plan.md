# DGX Spark + Qwen3.6-27B — Technical Implementation Plan

**Project:** On-Premise LLM Fine-Tuning Service for Pakistani Enterprises  
**Hardware:** NVIDIA DGX Spark (GB10 Grace Blackwell, 128GB unified memory)  
**Model:** Qwen/Qwen3.6-27B (Apache 2.0, 27B params, 262K context)  
**Target Clients:** Banks (36+ banking entities), Law Firms (200-500 corporate firms), Regulated Enterprises in Pakistan  
**Status:** Pre-implementation — Draft v1.1 (Updated with Pakistan regulatory deep-dive)

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                    CLIENT PREMISES                                  │
│                                                                     │
│  ┌────────────────────────────────────┐                             │
│  │       DGX Spark (Ubuntu/DGX OS)    │                             │
│  │  ┌─────┐  ┌──────────┐  ┌───────┐  │     ┌───────────────────┐  │
│  │  │NeMo │  │ Qwen3.6  │  │ vLLM  │  │     │   Client Network   │  │
│  │  │FT   │──│ 27B base │──│ Serve │──│─────│  (VPN/ZeroTier)    │  │
│  │  │Pipe │  │ (4-bit)  │  │ API   │  │     └─────────┬─────────┘  │
│  │  └─────┘  └──────────┘  └───────┘  │               │            │
│  │                                     │     ┌─────────▼─────────┐  │
│  │  ┌──────────────────────────────┐   │     │   Client Apps:    │  │
│  │  │  RAG Pipeline (Chroma/ES)    │   │     │  Web UI, Slack,   │  │
│  │  │  + Document Parser           │   │     │  Internal Portal  │  │
│  │  └──────────────────────────────┘   │     └───────────────────┘  │
│  └────────────────────────────────────┘                             │
│                                                                     │
│  ┌────────────────────────────────────┐                             │
│  │  YOUR REMOTE OPS (optional)        │                             │
│  │  - Monitoring (Prometheus/Grafana) │                             │
│  │  - Model update push via encrypted │                             │
│  │    tunnel (Tailscale/WireGuard)    │                             │
│  └────────────────────────────────────┘                             │
└─────────────────────────────────────────────────────────────────────┘
```

**Data Flow:**
1. Client uploads internal documents (contracts, policies, case files) via local web UI
2. Documents are parsed, chunked, embedded, and stored in local vector DB (ChromaDB on Spark)
3. Base Qwen3.6-27B is fine-tuned on a curated dataset using QLoRA via Unsloth/Axolotl
4. Fine-tuned LoRA adapter is merged or loaded alongside base model
5. vLLM serves the fine-tuned model via OpenAI-compatible API endpoint
6. Client apps query the model — data NEVER leaves premises

---

## 2. Phase 1: Environment Setup (Week 1-2)

### 2.1 DGX Spark Initial Setup

```bash
# 1. Unbox and power on — DGX Spark runs DGX OS (custom Ubuntu)
# 2. Initial setup via HDMI+USB keyboard or SSH after DHCP

# 3. Update system
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential git curl wget htop nvtop

# 4. Verify NVIDIA drivers and CUDA
nvidia-smi
# Expected: Blackwell GPU detected, CUDA 12.8+

# 5. Install NVIDIA Container Toolkit
sudo apt install -y nvidia-container-toolkit
sudo systemctl restart docker

# 6. Verify GPU access in containers
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```

### 2.2 Storage Layout

| Directory | Purpose | Est. Size |
|-----------|---------|:---------:|
| `/models/` | Base model weights (4-bit GGUF) | ~16 GB |
| `/datasets/` | Client training data (curated) | 1-50 GB |
| `/adapters/` | LoRA adapter checkpoints | 1-5 GB per client |
| `/rag_data/` | Vector store + document chunks | 10-100 GB |
| `/logs/` | Inference logs + audit trail | Varies |

### 2.3 Python Environment

```bash
# Create conda environment
conda create -n qwen-ft python=3.12 -y
conda activate qwen-ft

# Core ML frameworks
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate bitsandbytes peft trl
pip install unsloth
pip install vllm

# Document processing
pip install pymupdf langchain langchain-community chromadb sentence-transformers
pip install fastapi uvicorn python-multipart

# Monitoring
pip install prometheus-client psutil
```

---

## 3. Phase 2: Model Acquisition & Quantization (Week 2-3)

### 3.1 Download Qwen3.6-27B

```python
# download_model.py
from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen3.6-27B"
local_dir = "/models/qwen3.6-27b"

snapshot_download(
    repo_id=model_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True,
    token="<your_hf_token>"  # or use huggingface-cli login
)
```

**Why 4-bit on disk:** FP16 = ~54GB. 4-bit = ~16GB. Leaves ~112GB for training compute, KV cache, and system processes.

### 3.2 Quantize to 4-bit with Unsloth

```python
# quantize_model.py
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/models/qwen3.6-27b",
    max_seq_length=8192,  # Start small, expand later
    dtype=torch.bfloat16,
    load_in_4bit=True,      # 4-bit quantization
)

# Save quantized model locally
model.save_pretrained("/models/qwen3.6-27b-4bit")
tokenizer.save_pretrained("/models/qwen3.6-27b-4bit")
```

---

## 4. Phase 3: Fine-Tuning Pipeline (Week 3-6)

### 4.1 Dataset Preparation

**For legal firms:** Collect from public Pakistani legal sources for initial PoC:
- Supreme Court of Pakistan judgments (available on [sic.gov.pk](https://sic.gov.pk))
- Lahore High Court judgments
- Contract law templates
- Companies Act 2017

**For banking:** 
- SBP circulars and regulations (public)
- Banking Companies Ordinance 1962
- Sample KYC/AML policies (synthetic for dev)

**Dataset format (ShareGPT style):**
```json
{
  "conversations": [
    {
      "from": "system",
      "value": "You are a Pakistani legal AI assistant. Answer based on Pakistani law."
    },
    {
      "from": "human", 
      "value": "What is the limitation period for filing a civil suit in Pakistan?"
    },
    {
      "from": "gpt",
      "value": "Under the Limitation Act 1908, the limitation period varies by claim type. For most civil suits (e.g., breach of contract), the period is 3 years from the date the cause of action arose. For suits relating to immovable property, the period is typically 12 years. Specific periods are outlined in Schedule I of the Act."
    }
  ]
}
```

### 4.2 QLoRA Fine-Tuning Script

```python
# train_qlora.py
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq

max_seq_length = 8192  # Use shorter for faster iteration, scale up

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/models/qwen3.6-27b-4bit",
    max_seq_length=max_seq_length,
    dtype=torch.bfloat16,
    load_in_4bit=True,
)

# Add LoRA adapters — target the key attention layers
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                     # LoRA rank — 16 is good for domain adaptation
    lora_alpha=32,            # Scaling factor
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",  # Memory efficient
    random_state=42,
    max_seq_length=max_seq_length,
)

# Load formatted dataset
dataset = load_dataset("json", data_files="data/legal_finetune.jsonl", split="train")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    args=TrainingArguments(
        per_device_train_batch_size=2,    # Adjust based on 128GB memory
        gradient_accumulation_steps=4,    # Effective batch size = 8
        warmup_steps=20,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=False,                        # bf16 more stable
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        output_dir="/adapters/legal-v1",
        optim="adamw_8bit",               # Memory-efficient optimizer
        report_to="none",
    ),
)

# This will take ~2-6 hours on DGX Spark for a 1K-sample dataset
trainer.train()

# Save LoRA adapter (small — ~50MB)
model.save_pretrained("/adapters/legal-v1/final")
tokenizer.save_pretrained("/adapters/legal-v1/final")
```

### 4.3 Expected Training Time on DGX Spark

| Dataset Size | QLoRA (4-bit) | LoRA (16-bit) | Full Fine-Tune |
|:-----------:|:-------------:|:-------------:|:--------------:|
| 500 samples | ~1-2 hours | ~3-5 hours | ~8-12 hours |
| 1,000 samples | ~2-4 hours | ~6-10 hours | ~16-24 hours |
| 5,000 samples | ~10-20 hours | ~24-48 hours | ~72-96 hours |
| 10,000 samples | ~24-48 hours | ~48-96 hours | ~6-8 days |

**Recommendation:** Start with QLoRA (4-bit). It's fast, memory-efficient, and performs nearly as well as full fine-tune for domain adaptation. Only use full fine-tune when you need to teach new capabilities.

---

## 5. Phase 4: Inference Serving (Week 4-7)

### 5.1 vLLM Inference Server

```bash
# Serve the model with LoRA adapter loaded
python -m vllm.entrypoints.openai.api_server \
    --model /models/qwen3.6-27b-4bit \
    --enable-lora \
    --lora-modules legal-v1=/adapters/legal-v1/final \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.85 \
    --host 0.0.0.0 \
    --port 8000
```

### 5.2 Docker Compose for Production

```yaml
# docker-compose.yml
version: '3.8'
services:
  vllm-server:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
    volumes:
      - /models:/models:ro
      - /adapters:/adapters:ro
    command:
      - "--model /models/qwen3.6-27b-4bit"
      - "--enable-lora"
      - "--lora-modules legal-v1=/adapters/legal-v1/final"
      - "--max-model-len 32768"
      - "--gpu-memory-utilization 0.85"
      - "--host 0.0.0.0"
      - "--port 8000"
    ports:
      - "8000:8000"
    restart: always

  rag-api:
    build: ./rag-service
    runtime: nvidia
    volumes:
      - /rag_data:/rag_data
    environment:
      - LLM_API_URL=http://vllm-server:8000/v1
    ports:
      - "8080:8080"
    depends_on:
      - vllm-server
    restart: always

  web-ui:
    build: ./web-ui
    ports:
      - "3000:3000"
    environment:
      - API_URL=http://rag-api:8080
    depends_on:
      - rag-api
    restart: always
```

### 5.3 Testing the API

```bash
# Health check
curl http://localhost:8000/v1/models

# Chat completion
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "legal-v1",
    "messages": [
      {"role": "system", "content": "You are a Pakistani legal AI assistant."},
      {"role": "user", "content": "Explain the doctrine of precedent in Pakistan's legal system."}
    ],
    "temperature": 0.3,
    "max_tokens": 2048
  }'
```

---

## 6. Phase 5: RAG Pipeline (Week 5-7)

### 6.1 Document Ingestion

```python
# rag-service/ingest.py
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Embedding model (runs on CPU, lightweight)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Process documents
loader = PyMuPDFLoader("/rag_data/contract.pdf")
docs = loader.load()

# Chunk for RAG
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1024,
    chunk_overlap=128,
    separators=["\n\n", "\n", ".", " ", ""]
)
chunks = splitter.split_documents(docs)

# Store in vector DB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="/rag_data/chroma_db"
)
vectorstore.persist()
```

### 6.2 RAG-Enhanced Query Endpoint

```python
# rag-service/api.py
from fastapi import FastAPI, UploadFile, File
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI

app = FastAPI()

# Initialize on startup
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
vectorstore = Chroma(
    persist_directory="/rag_data/chroma_db",
    embedding_function=embeddings
)
llm_client = OpenAI(
    base_url="http://vllm-server:8000/v1",
    api_key="not-needed"
)

@app.post("/query")
async def query(text: str, model: str = "legal-v1"):
    # 1. Retrieve relevant context
    docs = vectorstore.similarity_search(text, k=5)
    context = "\n\n".join(d.page_content for d in docs)
    
    # 2. Generate with context
    response = llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": 
             f"You are a Pakistani legal AI assistant. Use the following context to answer:\n\n{context}"},
            {"role": "user", "content": text}
        ],
        temperature=0.3,
        max_tokens=2048
    )
    
    return {"answer": response.choices[0].message.content, "sources": ...}
```

---

## 7. Phase 6: Client Onboarding & Multi-Tenancy (Week 7-10)

### 7.1 Per-Client Adapter Strategy

```
/adapters/
├── bank-alfalah-v1/        # LoRA adapter for Bank Alfalah
├── bank-alfalah-v2/        # Updated version
├── hukum-legal-v1/         # LoRA adapter for Hukum Law Firm
├── faysal-bank-v1/         # Separate adapter
└── shared/                 # Base Urdu/English corrections
```

Load client-specific adapter at runtime:
```bash
python -m vllm.entrypoints.openai.api_server \
    --model /models/qwen3.6-27b-4bit \
    --enable-lora \
    --lora-modules \
        alfalah-v1=/adapters/bank-alfalah-v1/final, \
        hukum-v1=/adapters/hukum-legal-v1/final \
    --max-lora-rank 64
```

### 7.2 Security Hardening Checklist

- [ ] **Network isolation** — DGX Spark on client VLAN with VPN-only access
- [ ] **API authentication** — JWT tokens + IP whitelisting
- [ ] **Data encryption at rest** — LUKS full-disk encryption on Spark
- [ ] **Data encryption in transit** — mTLS between all services
- [ ] **Audit logging** — Every query logged with timestamp, user, prompt hash
- [ ] **PII redaction** — Regex + NER-based PII stripping before model processing
- [ ] **Rate limiting** — Prevent data exfiltration via excessive queries
- [ ] **Secure erase** — Protocol for returning/decommissioning Spark

---

## 8. Performance Benchmarks to Validate

| Test | Metric | Target | How to Measure |
|------|--------|:------:|----------------|
| Token generation | Tokens/sec | **30-50 tok/s** | vLLM internal metrics |
| Time-to-first-token | Latency | **< 500ms** | First token timing |
| QLoRA training throughput | Samples/sec | **1-3 / sec** | Trainer logging |
| Context ingestion | Pages/min | **100+ pages/min** | Pipeline timing |
| RAG query time | End-to-end | **< 3 seconds** | API response timing |
| 27B at 4-bit + KV cache | Memory used | **< 96 GB** | `nvidia-smi` / `htop` |

---

## 9. Suggested Milestones

| Milestone | Timeline | Deliverable |
|-----------|:--------:|-------------|
| M1: Hardware arrives + OS setup | Week 1 | DGX Spark running, SSH accessible |
| M2: Base model running in vLLM | Week 2 | OpenAI-compatible API responding |
| M3: Public legal dataset prepped | Week 3 | 500+ Q&A pairs from Pakistani law |
| M4: QLoRA fine-tuning works | Week 4 | Legal adapter producing valid answers |
| M5: RAG pipeline functional | Week 5 | Can upload PDF → query with context |
| M6: Web UI prototype | Week 6 | Client-facing chat interface |
| M7: Security audit + hardening | Week 8 | Pen test report, compliance checklist |
| M8: Pilot deployment | Week 10 | First client Spark deployed in production |

---

## 10. Cost Breakdown (Initial)

| Item | Est. Cost |
|------|:---------:|
| NVIDIA DGX Spark | ~$3,000-$4,000 USD |
| Monitor/Keyboard (headless) | ~$100 |
| Domain + SSL certs | ~$50/yr |
| Cloud VPS (monitoring fallback) | ~$30/mo |
| HuggingFace Pro (optional) | ~$9/mo |
| **Total initial outlay** | **~$3,200-$4,200** |
| Per-client deployment hardware | $3,000-$4,000 Spark + shipping |

---

## 11. Regulatory Deep-Dive (Pakistan Specific)

### 11.1 Why Pakistani Banks Will Buy This

| Regulation | Status | What It Means For You |
|------------|:------:|-----------------------|
| **SBP Prudential Regulations** | ✅ **Active & Enforced** | Banks CANNOT send customer data to foreign cloud AI. Core banking data must stay in Pakistan. Violation risks license revocation. |
| **PECA 2016** | ✅ Active (amended 2025) | Criminal penalties for data breaches — prosecutable under FIA. Offshoring client data to OpenAI/Anthropic creates criminal exposure. |
| **Personal Data Protection Bill 2023** | ⏳ Draft (expected soon) | Will create GDPR-style restrictions on cross-border data transfers with hefty fines. Passage will be a massive sales catalyst. |
| **SECP Rules** | ✅ Active | Insurance, asset managers, brokers — all face similar data localization pressure |
| **PTA Regulations** | ✅ Active | Telecom data subject to local storage rules |

### 11.2 Banking Market Breakdown

| Category | Count | Examples |
|----------|:-----:|----------|
| **Systemically Important Banks** | 4 | HBL, NBP, UBL, MCB |
| **Public Sector Banks** | 7 | NBP, Bank of Punjab, Sindh Bank, etc. |
| **Private Commercial Banks** | 11 | Alfalah, Al-Habib, ABL, JS Bank, Soneri, etc. |
| **Full Islamic Banks** | 6 | Meezan, Dubai Islamic, BankIslami, Al Baraka, etc. |
| **Foreign Banks (branches)** | ~8 | Citi, Deutsche, ICBC, HSBC, Standard Chartered |
| **Total banking entities** | **36+** | All have multi-branch operations, compliance departments, IT budgets |

### 11.3 Legal Market

- **~200,000 registered lawyers** in Pakistan; **~500+ corporate law firms**
- Concentrated in **Karachi, Lahore, Islamabad**
- **Near-zero AI adoption** — document review still done manually
- Attorney-client privilege means cloud AI is off-limits
- **Immediate use case:** Contract review, due diligence, case law retrieval

### 11.4 IT Sector Context

- **~17,000+ active IT/ITeS companies** (per PSEB)
- IT exports: significant contributor to services exports
- Enterprise AI adoption: **virtually untapped greenfield**
- Economic headwinds (2022-24) reduced startup funding 88% — companies now prefer **cost-effective on-prem** over expensive cloud APIs
- No local company currently offers on-prem LLM fine-tuning — **you'd be first**

### 11.5 Additional Model Clarification

**Qwen3.6-27B** (released April 2026, Apache 2.0) is confirmed as an official Qwen release. It has **5.68M HuggingFace downloads** (very popular). Key distinction from Qwen3-32B:

| Feature | Qwen3.6-27B (our pick) | Qwen3-32B (alternative) |
|---------|:----------------------:|:-----------------------:|
| Params | **27B** | 32.8B |
| Context | **262K native** (1M extendable) | 128K (YaRN) |
| Multimodal | ✅ Vision encoder included | ❌ Text only |
| Urdu support | ✅ (Qwen3.6 = Qwen3.5 variant = 119 languages) | ✅ (119 langs) |
| 4-bit size | **~14 GB** | ~17 GB |
| License | Apache 2.0 | Apache 2.0 |
| Released | April 2026 | April 2025 |

**Verdict:** Qwen3.6-27B is the better pick — smaller (fits more headroom on Spark), newer, has vision capabilities, larger context window.

---

## 12. Risk Areas & Mitigations

| Risk | Mitigation |
|------|-----------|
| **Qwen3.6 Urdu performance unknown** | Test on Urdu legal texts immediately. Fallback: fine-tune with synthetic Urdu data or use multilingual embedding model |
| **DGX Spark shipping delays** | Order immediately; parallel dev on a workstation with 48GB+ GPU |
| **Client data volume exceeds Spark capacity** | 128GB unified memory handles very large documents; use streaming for extreme cases |
| **Need to serve multiple clients from one Spark** | LoRA adapter hot-swapping — clients don't interfere |
| **Fine-tuning overfits small datasets** | Use LoRA rank 8-16, dropout 0.1, early stopping |
| **Export controls / shipping restrictions** | DGX Spark may have export restrictions to Pakistan. Check US BIS EAR rules. Consider shipping to UAE first if needed |

---

## 13. Useful Commands Cheat Sheet

```bash
# Quick GPU status
watch -n 2 nvidia-smi

# Monitor memory
htop

# View disk usage by model/data
du -sh /models/*

# Reload LoRA adapter without restarting
curl -X POST http://localhost:8000/v1/lora/load \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "legal-v2", "lora_path": "/adapters/legal-v2/final"}'

# Tail inference logs
journalctl -u vllm-server -f

# Save and restore vector DB backup
tar czf rag_backup_$(date +%Y%m%d).tar.gz /rag_data/chroma_db/
```

---

**Prepared by:** Hermes Agent  
**Date:** June 25, 2026  
**Status:** Draft — ready for cofounder review and iteration
