# On-Premise LLM Fine-Tuning Service for Pakistani Enterprises
## Merged Strategic & Technical Plan

**Prepared:** June 26, 2026  
**Model:** Qwen3.6-27B (Apache 2.0) + Gemma/Llama alternatives  
**Hardware:** NVIDIA DGX Spark + RTX PRO 6000 (two-tier)  
**Target Beachhead:** Karachi corporate law firms → Pakistani banks → regulated enterprises  

---

## 1. Executive Summary (TL;DR)

We will build Pakistan's first on-premise LLM fine-tuning service, deploying NVIDIA DGX Sparks at client premises for fully air-gapped AI. The **core product is not the model — it is the Pakistani Legal Corpus** — a curated, annotated dataset of Pakistani case law, statutes, regulations, and Shariah banking fatwas that no foreign AI provider can legally or practically replicate.

**Why now:** SBP prudential regulations criminalize sending customer data to foreign clouds. PECA 2016 adds criminal penalties for data breaches. PDPB (draft, expected soon) will create GDPR-style cross-border restrictions. Pakistani enterprises have tens of thousands of staff performing manual document review with **zero AI tooling** because every cloud AI solution is legally inaccessible.

**The offer:** A DGX Spark (128GB unified LPDDR5x, 273 GB/s bandwidth) sitting in the client's server room, running Qwen3.6-27B fine-tuned on their data via QLoRA. Data never leaves. Per-client LoRA adapters (~50 MB each) allow serving many clients from one Spark or dedicated units. Three-tier PKR pricing. 6-8 week paid PoC for law firms first, then banks.

**Hardware two-tier strategy:** DGX Spark (~$4,699 MSRP) at client sites for inference and light fine-tuning. RTX PRO 6000 ($7,999 MSRP, ~Rs3-3.5M landed) at the operator's premises for heavy training. This splits ~10-40 tok/s inference at the edge from bulk training at the hub.

**Kill criteria:** PoC shows no adoption (30-day no-buy signal), landed cost + duties kill TCO, Urdu accuracy can't be lifted beyond acceptable threshold, sales cycles exceed 12 months at <20% conversion, a local DPA-compliant cloud launches before we scale, or a hallucination liability event occurs.

---

## 2. Hardware & Architecture

### 2.1 Two-Tier Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                   CLIENT PREMISES (DGX Spark)                        │
│                                                                      │
│  ┌───────────────────────────────────────┐                           │
│  │ DGX Spark (Ubuntu/DGX OS)             │                           │
│  │ - GB10 Grace Blackwell SoC            │     ┌─────────────────┐  │
│  │ - 128GB unified LPDDR5x (273 GB/s)    │     │  Client Network │  │
│  │ - NVFP4 + FP4 Tensor Cores            │     │  (VPN/VLAN)     │  │
│  │ ┌──────┐ ┌──────────┐ ┌───────────┐  │     └────────┬────────┘  │
│  │ │NeMo  │ │ Qwen3.6  │ │ vLLM     │  │              │           │
│  │ │FT    │◄┤ 27B base │►│ Serve    │──┤──────────────┘           │
│  │ │Pipe  │ │ (4-bit)  │ │ API      │  │                          │
│  │ └──────┘ └──────────┘ └───────────┘  │                          │
│  │ ┌─────────────────────────────────┐  │                          │
│  │ │ RAG Pipeline (ChromaDB)         │  │                          │
│  │ │ + Document Parser (PyMuPDF)     │  │                          │
│  │ └─────────────────────────────────┘  │                          │
│  └───────────────────────────────────────┘                          │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
                              ▲ (encrypted tunnel, optional)
                              │
┌─────────────────────────────────────────────────────────────────────┐
│                   OPERATOR PREMISES (RTX PRO 6000)                  │
│                                                                     │
│  ┌───────────────────────────────────────┐                          │
│  │ RTX PRO 6000 Workstation              │                          │
│  │ - NVIDIA Blackwell, 96GB VRAM        │                          │
│  │ - ~Rs3-3.5M landed cost in Pakistan  │                          │
│  │ - Used for: bulk training, dataset    │                          │
│  │   curation, adapter generation,        │                          │
│  │   evaluation, synthetic data creation │                          │
│  └───────────────────────────────────────┘                          │
│                                                                     │
│  ┌───────────────────────────────────────┐                          │
│  │ Central Services:                     │                          │
│  │ - Prometheus/Grafana monitoring       │                          │
│  │ - Central model registry              │                          │
│  │ - Adapter distribution hub            │                          │
│  │ - Synthetic Urdu data generation      │                          │
│  │ - Client dashboard                    │                          │
│  └───────────────────────────────────────┘                          │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 DGX Spark Specifications (GB10 Grace Blackwell)

| Spec | Value |
|------|-------|
| **MSRP** | $4,699 (raised from $3,999 Feb 2026) |
| **SoC** | NVIDIA GB10 Grace Blackwell |
| **Unified Memory** | 128GB LPDDR5x, **273 GB/s bandwidth** |
| **FP4 Tensor Cores** | NVFP4 support for 4-bit inference |
| **Inference (27B 4-bit)** | ~**10-40 tok/s** (varies by batch size, seq len, GPU clock) |
| **Power** | 100-250W (trivially UPS-backed in Pakistan) |
| **OS** | DGX OS (custom Ubuntu) |
| **Network** | 10GbE, WiFi 7 |
| **Dimensions** | Desktop form factor, ~5kg |

### 2.3 RTX PRO 6000 (Training Hub)

| Spec | Value |
|------|-------|
| **MSRP** | $7,999 USD |
| **VRAM** | 96GB GDDR7 |
| **Landed Cost (Pakistan)** | ~Rs3-3.5M (after +30-55% duties/freight) |
| **Use** | Full batch training, large dataset curation, synthetic data gen |
| **Training speed (27B QLoRA)** | ~3-5x faster than DGX Spark alone |

### 2.4 Data Flow

1. Client uploads internal documents (contracts, policies, case files) via local web UI
2. Documents parsed (PyMuPDF), chunked (RecursiveCharacterTextSplitter), embedded (multilingual MiniLM), stored in local ChromaDB
3. Base model QLoRA fine-tuned on curated dataset using Unsloth on operator's RTX 6000 (or client's Spark for small runs)
4. Fine-tuned LoRA adapter (~50 MB) shipped to client Spark via encrypted tunnel or USB
5. vLLM serves the fine-tuned model via OpenAI-compatible API
6. Client apps query — data **NEVER leaves premises** (except optional anonymized telemetry)

---

## 3. Model Strategy

### 3.1 Primary Model: Qwen3.6-27B (Default)

| Feature | Value |
|---------|-------|
| **Params** | 27B |
| **Context** | 262K native (extendable to 1M) |
| **4-bit size** | ~14-16 GB (leaves ~112 GB for KV cache + training) |
| **License** | ✅ Apache 2.0 (no commercial restrictions) |
| **Multimodal** | Vision encoder included |
| **Languages** | 119 languages incl. Urdu (Qwen3.5 variant lineage) |
| **HuggingFace downloads** | 5.68M+ |
| **Released** | April 2026 |

**Why Qwen3.6-27B:** Best capability-per-GB ratio for the DGX Spark's 128GB unified memory. FP16 = ~54 GB → 4-bit = ~14 GB. Leaves headroom for KV cache at 32K context, RAG pipeline, and training compute.

### 3.2 China-Averse Client Alternatives

**Risk:** Some Pakistani banks and law firms (especially those with US correspondent relationships or defense-related clients) may refuse Chinese-origin models on geopolitical grounds.

**Fallback models (Apache 2.0 or permissive license):**

| Model | Params | Context | 4-bit Size | Why |
|-------|--------|---------|:----------:|-----|
| **Gemma 3 27B** (Google) | 27B | 128K | ~16 GB | Strong Urdu, no China concern, Apache 2.0 |
| **Llama 4 17B** (Meta) | 17B | 256K | ~10 GB | Lighter/faster, stronger English legal |
| **Aya Expanse 32B** (Cohere) | 32B | 128K | ~18 GB | Best multilingual, built for non-English |
| **Mistral Small 3.1** | 24B | 128K | ~14 GB | Apache 2.0, strong reasoning |

**Strategy:** Sell the platform, not the model. Default = Qwen3.6-27B. If client pushes back on China, swap to Gemma 3 27B or Meta Llama 4 17B with zero architecture changes — the LoRA adapter + vLLM serving pipeline is model-agnostic.

### 3.3 Urdu Language Strategy

**Current state:** Qwen3.6 supports Urdu but real-world Urdu legal performance is unverified. The Urdu legal register (official/court Urdu mixed with English legal terms, known as "angrezi-Urdu" legal hybrid) is a distinct challenge.

**Benchmark findings (from Claude's report):**
- Qwen: Adequate Urdu but not specialized
- Gemma (Google): Stronger Urdu capabilities
- **Aya Expanse (Cohere): Best multilingual performance, built for non-English**

**Strategy to lift Urdu accuracy:**

1. **Immediate:** Test all candidate models on a 200-sample Urdu legal Q&A benchmark (extracted from Pakistani Supreme Court judgments)
2. **Curate:** Build Urdu legal dataset from PLD (Pakistan Legal Decisions) publishers, SBP Urdu circulars, and Sindh High Court Urdu judgments
3. **Fine-tune:** Use the curated Urdu legal corpus for QLoRA fine-tuning — domain-specific fine-tuning can lift Urdu accuracy substantially even from a weaker base
4. **Fallback:** If Qwen Urdu remains weak after fine-tuning, switch to Gemma 3 27B or Aya Expanse as the base model
5. **Embedding:** Use `paraphrase-multilingual-MiniLM-L12-v2` (50+ languages) for RAG document retrieval in Urdu/English mixed contexts

### 3.4 Model Acquisition & Quantization (Concrete Code)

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
    token="<your_hf_token>"
)
```

```python
# quantize_model.py
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/models/qwen3.6-27b",
    max_seq_length=8192,
    dtype=torch.bfloat16,
    load_in_4bit=True,
)

model.save_pretrained("/models/qwen3.6-27b-4bit")
tokenizer.save_pretrained("/models/qwen3.6-27b-4bit")
```

---

## 4. The Real Product: Pakistani Legal Corpus as the Moat

**The core insight:** The durable competitive advantage is not the hardware or the fine-tuning pipeline — it is the **Pakistani Legal Corpus (PLC)** . This is what competitors cannot replicate quickly, what clients actually need, and what locks in switching costs.

### 4.1 What the PLC Includes

| Component | Source | Status |
|-----------|--------|--------|
| Supreme Court of Pakistan judgments (1956-present) | sic.gov.pk, PLD publishers | Available / licensing needed |
| Lahore High Court judgments | lhc.gov.pk | Available |
| Sindh High Court judgments | shc.gov.pk | Available |
| Federal Shariat Court judgments | fsc.gov.pk | Available |
| SBP circulars & regulations (English + Urdu) | sbp.org.pk | Public domain |
| Banking Companies Ordinance 1962 | NA | Public domain |
| Companies Act 2017 | SECP | Public domain |
| Contract Act 1872, Limitation Act 1908 | NA | Public domain |
| Pakistani Q&A pairs from bar exam prep | Various | Need to curate |
| Shariah banking fatwas & rulings | SBP/Ibrahim | Need to license |
| Synthetic Urdu legal Q&A (generated) | Self-generated | Phase 2 |

### 4.2 Dataset Format (ShareGPT style)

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

### 4.3 Why This Is a True Moat

1. **Legal barriers:** Pakistani case law cannot be legally scraped and used by foreign AI providers without licensing — and no Pakistani legal publisher has licensed their corpus to OpenAI/Google/Anthropic
2. **Domain depth:** A general model (GPT-4o, Claude) can answer "what is limitation period" generically, but cannot cite specific PLD 2023 SC 123 or explain how Pakistani Qanun-e-Shahadat differs from English evidence law
3. **Urdu-English hybrid:** The Pakistani legal register mixes Urdu legal terms, English statutory language, and Perso-Arabic fiqh terminology — this hybrid is not well-served by any existing model
4. **Switching cost:** Once a client's RAG pipeline is indexed on the PLC and their fine-tuned adapter references specific Pakistani judgments, switching to a competitor requires re-indexing their entire knowledge base
5. **Synthetic data flywheel:** Each client engagement generates more curated legal Q&A (anonymized, redacted), improving the corpus for all future clients

---

## 5. Regulatory Landscape

### 5.1 Key Regulations That Drive Demand

| Regulation | Status | Impact on Our Business |
|------------|:------:|------------------------|
| **SBP Prudential Regulations** | ✅ **Active & Enforced** | Banks CANNOT send customer data to foreign cloud AI. Core banking data must stay in Pakistan. Violation risks license revocation. **This is our #1 sales argument.** |
| **PECA 2016 (amended 2025)** | ✅ Active | Criminal penalties for data breaches — prosecutable under FIA. Offshoring client data to OpenAI/Anthropic creates criminal liability for bank executives. |
| **Personal Data Protection Bill (PDPB)** | ⏳ **Still draft, not law** | Will create GDPR-style restrictions on cross-border data transfers with hefty fines. Passage will be a massive sales catalyst. Currently in parliamentary committee. |
| **SECP Rules** | ✅ Active | Insurance, asset managers, brokers — all face similar data localization pressure |
| **PTA Regulations** | ✅ Active | Telecom data subject to local storage rules |
| **Attorney-Client Privilege** | ✅ Strong | Law firms cannot use cloud AI for client matters — privilege is lost if data passes through foreign servers |

### 5.2 What PDPB Still Being Draft Means

- **Status quo bias:** Banks cite "pending regulation" as a reason to delay purchasing. They argue they can use cloud AI until the law actually passes.
- **Counter-argument:** SBP regulations are already active and enforced. Banks are already in violation if using cloud AI for customer data processing.
- **Sales acceleration catalyst:** When PDPB passes (likely within 12-18 months), expect a surge of compliance-driven purchases.

### 5.3 Banking Market Breakdown

| Category | Count | Examples |
|----------|:-----:|----------|
| Systemically Important Banks | 4 | HBL, NBP, UBL, MCB |
| Public Sector Banks | 7 | NBP, Bank of Punjab, Sindh Bank, etc. |
| Private Commercial Banks | 11 | Alfalah, Al-Habib, ABL, JS Bank, Soneri, etc. |
| Full Islamic Banks | 6 | Meezan, Dubai Islamic, BankIslami, Al Baraka, etc. |
| Foreign Bank Branches | ~8 | Citi, Deutsche, ICBC, HSBC, Standard Chartered |

**Total banking entities: 36+** — all with multi-branch operations, compliance departments, and significant IT budgets.

### 5.4 Legal Market

- ~200,000 registered lawyers in Pakistan
- ~500+ corporate law firms (concentrated in Karachi, Lahore, Islamabad)
- **Near-zero AI adoption** — document review still done manually
- Attorney-client privilege means cloud AI is off-limits
- Immediate use case: Contract review, due diligence, case law retrieval

---

## 6. Market Sizing & Competition

### 6.1 Total Addressable Market (TAM)

| Segment | Est. Entities | Est. Annual Budget | Total Opportunity |
|---------|:------------:|:-----------------:|:-----------------:|
| Corporate Law Firms (top 200) | 200 | ₨3-5M/yr (Starter tier) | ₨600M-1B |
| Banks (36 entities) | 36 | ₨8-15M/yr (Professional) | ₨288M-540M |
| Insurance Companies | ~40 | ₨8-15M/yr | ₨320M-600M |
| Asset Managers & Brokers | ~30 | ₨8-15M/yr | ₨240M-450M |
| Large Regulated Corporates | ~100 | ₨8-20M/yr | ₨800M-2B |
| **Total** | **~406** | | **₨2.25B-4.6B** |

Note: This is the addressable market for the first 3-5 years. Long-term, the IT/ITeS sector (~17,000 companies per PSEB) represents a much larger expansion opportunity.

### 6.2 Competitors

| Competitor | Offering | Weakness vs. Us |
|------------|----------|-----------------|
| **Pakistan Law Bot** | Chatbot, cloud-based | No on-prem, no fine-tuning, no data privacy guarantee |
| **Lawgpt.pk** | Cloud LLM for lawyers | Cloud-based = violates attorney-client privilege; generic model |
| **Wakeel AI** | Legal research tool | Web-only, not deployable on-prem, no customization |
| **International** (OpenAI, Anthropic, Google) | Cloud APIs | Illegal under SBP/PECA regulations; cannot be air-gapped |
| **AWS/GCP/Azure** | Cloud model hosting | Same regulatory issue; data leaves Pakistan |
| **Future local copycats** | TBD | We have first-mover advantage + curated PLC corpus as moat |

**Competitive advantage:** No current competitor offers on-premise deployment with a Pakistani legal corpus fine-tuned model. We would be first to market with this specific combination.

---

## 7. Technical Implementation

### 7.1 Merged Timeline (10-Week Milestone Plan)

| Milestone | Timeline | Deliverable | Code/Config Reference |
|-----------|:--------:|-------------|-----------------------|
| **M1:** Hardware arrives + OS setup | Week 1 | DGX Spark running, SSH accessible, NVIDIA drivers verified | `nvidia-smi`, Docker GPU test |
| **M2:** Base model running in vLLM | Week 2 | OpenAI-compatible API responding | vLLM server with Qwen3.6-27B 4-bit |
| **M3:** Public legal dataset prep | Week 3 | 500+ Q&A pairs from Pakistani law + Urdu benchmark | `data/legal_finetune.jsonl` |
| **M4:** QLoRA fine-tuning works | Week 4 | Legal adapter producing valid answers | `train_qlora.py` (Unsloth + SFTTrainer) |
| **M5:** RAG pipeline functional | Week 5 | Upload PDF → query with context flow | `rag-service/ingest.py`, `rag-service/api.py` |
| **M6:** Web UI prototype | Week 6 | Client-facing chat interface, document upload | Docker Compose web-ui service |
| **M7:** Security audit + hardening | Week 8 | Pen test report, compliance checklist, encryption | Security hardening checklist |
| **M8:** Performance benchmarking | Week 9 | tok/s, latency, memory, Urdu accuracy numbers | Benchmarks against 200-sample Urdu test |
| **M9:** Pilot deployment | Week 10 | First client (Karachi law firm) Spark deployed | Production Docker Compose stack |

### 7.2 QLoRA Fine-Tuning Script

```python
# train_qlora.py
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq

max_seq_length = 8192

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/models/qwen3.6-27b-4bit",
    max_seq_length=max_seq_length,
    dtype=torch.bfloat16,
    load_in_4bit=True,
)

# Add LoRA adapters — target key attention layers
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
    max_seq_length=max_seq_length,
)

dataset = load_dataset("json", data_files="data/legal_finetune.jsonl", split="train")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=20,
        num_train_epochs=3,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        output_dir="/adapters/legal-v1",
        optim="adamw_8bit",
        report_to="none",
    ),
)

trainer.train()

model.save_pretrained("/adapters/legal-v1/final")
tokenizer.save_pretrained("/adapters/legal-v1/final")
```

### 7.3 Expected Training Time

| Dataset Size | QLoRA (4-bit on Spark) | QLoRA (4-bit on RTX 6000) |
|:-----------:|:---------------------:|:-------------------------:|
| 500 samples | ~1-2 hours | ~20-40 minutes |
| 1,000 samples | ~2-4 hours | ~40-80 minutes |
| 5,000 samples | ~10-20 hours | ~3-6 hours |
| 10,000 samples | ~24-48 hours | ~8-16 hours |

### 7.4 Inference Serving (vLLM + Docker Compose)

```bash
# Serve with LoRA adapter loaded on DGX Spark
python -m vllm.entrypoints.openai.api_server \
    --model /models/qwen3.6-27b-4bit \
    --enable-lora \
    --lora-modules legal-v1=/adapters/legal-v1/final \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.85 \
    --host 0.0.0.0 \
    --port 8000
```

```yaml
# docker-compose.yml (production deployment)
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

### 7.5 RAG Pipeline (ChromaDB)

```python
# rag-service/ingest.py
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Multilingual embedding model (runs on CPU)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

loader = PyMuPDFLoader("/rag_data/contract.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1024, chunk_overlap=128,
    separators=["\n\n", "\n", ".", " ", ""]
)
chunks = splitter.split_documents(docs)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="/rag_data/chroma_db"
)
vectorstore.persist()
```

```python
# rag-service/api.py
from fastapi import FastAPI
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI

app = FastAPI()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
vectorstore = Chroma(
    persist_directory="/rag_data/chroma_db",
    embedding_function=embeddings
)
llm_client = OpenAI(
    base_url="http://vllm-server:8000/v1", api_key="not-needed"
)

@app.post("/query")
async def query(text: str, model: str = "legal-v1"):
    docs = vectorstore.similarity_search(text, k=5)
    context = "\n\n".join(d.page_content for d in docs)
    response = llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content":
             f"You are a Pakistani legal AI assistant. Use this context:\n\n{context}"},
            {"role": "user", "content": text}
        ],
        temperature=0.3, max_tokens=2048
    )
    return {"answer": response.choices[0].message.content}
```

### 7.6 Performance Benchmarks (Expected)

| Test | Metric | Target | Measurement Method |
|------|--------|:------:|-------------------|
| Token generation | Tokens/sec | **10-40 tok/s** (DGX Spark) | vLLM internal metrics |
| Time-to-first-token | Latency | **< 500ms** | First token timing |
| QLoRA training throughput | Samples/sec | 1-3 / sec (Spark) / 3-10 (RTX 6000) | Trainer logging |
| Context ingestion | Pages/min | 100+ pages/min | Pipeline timing |
| RAG query time | End-to-end | < 3 seconds | API response timing |
| 27B at 4-bit + KV cache | Memory used | **< 96 GB** | `nvidia-smi` / `htop` |
| Memory bandwidth | GB/s | **273 GB/s max** | Blackwell benchmarks |

---

## 8. Deployment Patterns

### 8.1 Air-Gapped (Fully Isolated)

**Use case:** Banks, classified government work, defense contractors.

- DGX Spark has no network connectivity to the internet
- Model + adapter shipped via encrypted USB drive
- All updates done in-person by engineer with physical access
- Zero external dependencies at runtime (all Docker images cached locally)
- Monitoring via local Prometheus (no remote export)
- **Security level:** Maximum
- **Operational cost:** Highest (physical visits for updates)

### 8.2 On-Prem Hosted (Operator-Managed)

**Use case:** Law firms, insurance companies, most regulated entities.

- DGX Spark at client premises with outbound-only VPN to operator
- Monitoring data (anonymized) pushed to operator's Grafana
- Model updates pushed via encrypted tunnel (Tailscale/WireGuard)
- Client data never leaves — only metadata and performance metrics
- **Security level:** High
- **Operational cost:** Medium (remote management, occasional visits)

### 8.3 Hybrid (Operator Training + Client Inference)

**Use case:** Default recommended pattern for most clients.

- Heavy training runs on operator's RTX PRO 6000
- Trained LoRA adapter (~50 MB) pushed to client's DGX Spark
- Client does inference and light fine-tuning locally
- Synthetic data generation and evaluation on operator side
- **Security level:** High (adapter only, no raw data transferred)
- **Operational cost:** Optimal (shared training hardware)

### 8.4 Per-Client LoRA Adapter Strategy

```
/adapters/
├── bank-alfalah-v1/        # LoRA adapter for Bank Alfalah
├── bank-alfalah-v2/        # Updated version
├── hukum-legal-v1/         # LoRA adapter for Hukum Law Firm
├── faysal-bank-v1/         # Separate adapter
├── shared/                 # Base Urdu/English corrections + PLC base
└── plc-corpus-v1/          # Shared Pakistani Legal Corpus adapter
```

Load multiple client adapters simultaneously:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model /models/qwen3.6-27b-4bit \
    --enable-lora \
    --lora-modules \
        alfalah-v1=/adapters/bank-alfalah-v1/final, \
        hukum-v1=/adapters/hukum-legal-v1/final \
    --max-lora-rank 64
```

---

## 9. Pricing & Unit Economics

### 9.1 Three Pricing Tiers (PKR)

| Tier | Price (PKR/yr) | Price (USD est.) | What's Included |
|:----:|:--------------:|:----------------:|-----------------|
| **Starter** | **₨3-5M** | ~$10,000-17,000 | Single law firm, 1 DGX Spark, shared PLC adapter, email support, 2 rounds of fine-tuning per year |
| **Professional** | **₨8-15M** | ~$27,000-50,000 | Mid-size bank/insurance, dedicated Spark, dedicated LoRA adapter, RAG pipeline setup, SLA 4hr response, 4 rounds of fine-tuning, monitoring dashboard |
| **Enterprise** | **₨20-40M** | ~$67,000-135,000 | Large bank (HBL/UBL), 2+ Sparks (HA pair), dedicated training sessions, on-site engineer, custom integrations, SLA 1hr, 6+ fine-tuning rounds, compliance audit support |

**Note:** Hardware (DGX Spark at ~$4,699 + shipping/duties) is an additional one-time capex for the client, or we can include it in a 3-year lease model at ~₨12-18M total cost.

### 9.2 Operator Unit Economics (Claude's 3-Year TCO Comparison)

| Scenario | Year 1 | Year 2 | Year 3 | 3-Year Total |
|----------|:------:|:------:|:------:|:------------:|
| **DGX Spark at client + RTX 6000 at operator** (recommended) | Rs14.1M | Rs7.5M | Rs7.5M | **Rs29.1M** |
| RTX 6000 at client only (no Spark) | Rs11.5M | Rs7.0M | Rs7.0M | Rs25.5M |
| Cloud API equivalent (ChatGPT Team x10 seats) | Rs1.8M | Rs1.8M | Rs1.8M | Rs5.4M |

**Why our model wins despite higher upfront:** Cloud API violates SBP/PECA regulations. This comparison is not the customer choosing between us and ChatGPT — they **legally cannot use ChatGPT** for regulated data. The relevant comparison is between our solution and doing nothing (manual document review, which costs far more in salaries).

### 9.3 Operator Cost Structure

| Item | Est. Monthly Cost (PKR) | Notes |
|------|:-----------------------:|-------|
| ML Engineer (1-2 FTE) | Rs122K-210K/month | Senior range for experienced engineers |
| Office + power + internet | Rs50K-100K/month | UPS-backed, redundant fiber |
| Cloud VPS (monitoring fallback) | Rs15K-30K/month | Minimal |
| Domain + SSL + tools | Rs5K/month | |
| RTX 6000 workstation amortized | Rs125K-175K/month | Rs3-3.5M over 24 months |
| **Total monthly burn** | **Rs317K-520K** | ~$1,060-1,740/month |

**Revenue needed to break even:** 2 clients on Starter tier (₨3-5M/yr = ₨250K-417K/mo each) covers the full operation. Everything beyond that is margin.

### 9.4 Client Business Case

For a 50-lawyer firm paying ₨3-5M/yr for Starter:
- **Equivalent cost:** ~₨5K-8K/lawyer/month
- **Time saved:** Each lawyer spends ~4-6 hrs/week on document review
- **Productivity gain:** 10-15% billable hour increase easily covers the cost
- **Risk reduction:** Eliminates manual review errors in contract due diligence
- **Win rate impact:** Faster case law retrieval improves argument preparation

---

## 10. Go-to-Market Plan

### 10.1 Beachhead Strategy: Karachi Law Firms First

**Phase 1 — Paid PoC (Weeks 1-8)**

**Target profile:** 20-50 lawyer corporate firm in Karachi, doing contract review / due diligence / litigation.

**PoC structure (paid, 6-8 weeks):**
1. Deploy DGX Spark at firm's premises (or a loaner unit)
2. Load base Qwen3.6-27B + generic legal adapter
3. Index 500-1,000 of the firm's own documents into RAG pipeline
4. Fine-tune on 100 curated firm-specific Q&A pairs
5. Demo to partners: "Find all force majeure clauses in these 50 contracts" → 30 seconds vs. 2 days
6. Convert to ₨3-5M/yr Starter subscription

**PoC pricing:** Rs300K-500K one-time fee (covers deployment + fine-tuning). Fully creditable against Year 1 subscription if they convert.

**Why law firms first:**
- Sales cycle: **2-4 months** (vs. 6-12 months for banks)
- Decision maker: Senior partner (one person, not a committee)
- Pain point: Massive document volume, no current tools, clear ROI
- Attorney-client privilege: Creates urgency (cloud AI is literally illegal)
- Referenceability: Once 3-5 Karachi law firms sign, other firms follow

**Target list (Karachi corporate firms):**
- Vellani & Vellani
- Surridge & Beecheno
- Faisal Hussain & Co.
- Haidermota & Co.
- Rizvi, Issa, Afridi & Angell

### 10.2 Phase 2: Banks (Second Wave)

**Timeline:** After 3-5 law firm wins (Month 4-6 onwards)

**Sales cycle:** 6-12 months. Bank purchasing involves:
- IT committee evaluation → Compliance review → Legal department sign-off → Procurement → Board approval
- Expect 3-6 meetings, 2-3 RFPs, 1 proof-of-technology

**Bank entry strategy:**
1. Target smaller Islamic banks first (6-12 month cycle vs. 12+ for top 4)
2. Leverage law firm clients as referrals (banks work with law firms)
3. Lead with regulatory compliance ("You're currently violating SBP regulations by using cloud AI")
4. Offer a "compliance audit" as a free value-add service
5. Position as a capital expenditure with 3-year depreciation, not operational expense

### 10.3 Phase 3: Insurance + Asset Managers + Brokers

**Timeline:** Month 8-12 onwards

- ~40 insurance companies (SECP regulated, same data localization rules)
- ~30 asset managers and brokers
- Smaller budgets but faster decision-making than banks
- Offer lower-tier Professional pricing (₨5-8M/yr)

### 10.4 Sales Process

1. **Cold reach:** LinkedIn + email to partner/CIO with regulatory compliance angle
2. **Initial meeting:** 30-min call explaining SBP/PECA risks + on-prem demo
3. **Paid PoC proposal:** Rs300K-500K, 6-8 weeks, includes deployment + fine-tuning
4. **PoC execution:** Deploy Spark, index documents, fine-tune, produce ROI report
5. **Conversion:** Present ROI data, 3-tier pricing, negotiate annual subscription
6. **Expansion:** Additional departments, more Sparks, deeper training

### 10.5 Marketing Assets Already Created

- **Pitch deck:** `/Users/macm1/src/hermes-playground/pitch-deck-onprem-llm-pakistan.html` — interactive HTML presentation covering architecture, pricing, market, and regulatory case
- **GitHub repo:** `ClankerJZ/confidential-ai-pakistan` — codebase with fine-tuning scripts, Docker Compose, RAG pipeline, and deployment docs

---

## 11. Risks & Kill Criteria

### 11.1 Risk Matrix

| Risk | Probability | Impact | Mitigation |
|------|:----------:|:------:|------------|
| **Qwen3.6 Urdu performance weak** | Medium | High | Have Gemma 3 27B and Aya Expanse as fallback; invest in Urdu synthetic data generation |
| **Customs duties destroy TCO (+30-55%)** | High | Medium | Ship DGX Spark via UAE (duty-free re-export); fight classification as "computer" vs "GPU" |
| **DGX Spark export controls** | Medium | High | BIS EAR rules may restrict to Pakistan. Options: ship to UAE first, or use alternative consumer GPU setup |
| **Sales cycles >12 months for banks** | High | Medium | Start with law firms (2-4 mo cycles). Banks are phase 2. If law firms don't convert, pivot entirely. |
| **Client decides to wait for PDPB to pass** | Medium | Low | SBP regulations already active. Use SBP compliance as lever, not PDPB. |
| **Chinese-model client rejection** | Medium | Medium | Offer Gemma/Llama alternatives immediately. Don't lead with Qwen in initial pitch. |
| **Internal competitor (bank builds in-house)** | Low | Medium | Most banks lack ML talent. Our corpus + pipeline are hard to replicate. Offer white-label option. |
| **Local DPA-compliant cloud launches** | Medium | High | This is a kill criterion. If AWS/GCP opens a Pakistan region with DPA certification, our entire value prop weakens. |
| **Power instability / load shedding** | Low | Low | DGX Spark 100-250W = easily UPS-backed. Standard UPS (Rs15K-30K) gives 30-60 min runtime. |
| **Hallucination liability event** | Low | Critical | Disclaimers in every output. Audit trails. Human-in-the-loop for legal advice. Errors & omissions insurance. |

### 11.2 Kill Criteria (When to Shut Down)

1. **PoC shows no adoption:** After 3 paid PoCs with law firms, if ~30 days post-PoC yields zero conversion → pivot business model or shut down.

2. **Landed cost kills TCO:** If DGX Spark total landed cost in Pakistan exceeds $8,000 (vs. $4,699 MSRP) after duties, freight, and broker fees → the unit economics don't work for Starter tier. Reconsider.

3. **Urdu accuracy can't be lifted:** If, after dedicated fine-tuning on the Pakistani Legal Corpus, the model's Urdu legal output is still below acceptable quality (benchmarked against a 200-sample Urdu legal test set) → the product doesn't solve the real need. Pivot to English-only law firm niche or abandon.

4. **Sales cycles >12 months at <20% conversion:** If after 12 months of operation, average sales cycle exceeds 12 months AND conversion rate is below 20% → the market isn't ready or our value prop isn't clear enough.

5. **DPA-compliant in-country cloud launches:** If AWS, GCP, or Azure launches a Pakistan-based data center with a Data Processing Addendum that satisfies SBP/PECA requirements → our primary sales argument disappears. We would compete on price and convenience, which is much harder.

6. **Hallucination liability event:** If a client suffers demonstrable financial loss due to model hallucination and litigation follows → the liability risk may be uninsurable or the reputational damage terminal.

---

## 12. Operations in Pakistan

### 12.1 Importing Hardware (Customs & Duties)

| Item | Duty Classification | Estimated Duty | Notes |
|------|:-------------------:|:--------------:|-------|
| **DGX Spark** | "Computer" (8471.50) | ~**36% GPU duty uncertain** for complete computer | If classified as "GPU/server" → 36%. If "computer" → ~15-20%. Legal ruling needed. |
| **RTX PRO 6000** | "GPU" (8471.80) | ~36% | Clearer classification as computer component |
| **Shipping + insurance** | — | ~5-10% of value | Port clearing, customs broker fees (~Rs50K) |
| **Total landed cost premium** | — | **+30-55%** over MSRP | Depends on classification and shipping route |

**Mitigation strategy:** Ship DGX Spark to UAE first (duty-free), have a team member bring it in as personal baggage. For commercial shipments, engage a Pakistani customs broker and argue classification as "portable digital computer" (lower duty rate).

### 12.2 Power & Infrastructure

| Requirement | Solution | Cost |
|-------------|----------|:----:|
| **Power (100-250W per Spark)** | Standard UPS (1,500VA) | Rs15K-30K |
| **UPS runtime** | 30-60 minutes per Spark | Included |
| **Air conditioning** | Standard office AC sufficient | Already present in client server rooms |
| **Internet** | Redundant fiber (PTCL + StormFiber) | Rs15K-30K/mo |
| **Physical security** | Locked server rack | Rs50K-100K |

**Key advantage:** DGX Spark's 100-250W power draw means any standard Pakistani office UPS can handle it — no need for diesel generators or industrial power solutions.

### 12.3 Talent Costs

| Role | Monthly Salary (PKR) | Monthly Salary (USD) | Notes |
|------|:-------------------:|:--------------------:|-------|
| **ML Engineer** | Rs122K-210K | $410-700 | Experienced with PyTorch, Transformers, fine-tuning |
| **Full-Stack Developer** | Rs100K-180K | $335-600 | Web UI, API, Docker |
| **Legal Domain Specialist** | Rs80K-150K | $270-500 | LLB + tech interest, helps curate dataset |
| **Sales / BD Manager** | Rs100K-200K | $335-670 | Legal/enterprise B2B experience preferred |
| **IT Support / DevOps** | Rs80K-120K | $270-400 | On-site deployments, hardware setup |

**Team needed to start:** 2 ML Engineers + 1 Full-Stack + 1 Legal Specialist + 1 Sales = ~Rs600K-860K/mo total burn.

### 12.4 Support Model

| Tier | Response Time | Availability | Who |
|:----:|:-------------:|:------------:|-----|
| **T1** | < 4 hours | Business hours | On-site IT (client's staff, trained by us) |
| **T2** | < 1 hour | 12x6 | Our engineer (remote via encrypted tunnel) |
| **T3** | < 24 hours | On-call | Our ML lead (physical visit if needed) |

**Service Level Agreements:**
- Professional tier: T2 within 4 hours, 99.5% inference uptime
- Enterprise tier: T2 within 1 hour, 99.9% uptime, on-site engineer within 24 hours

### 12.5 Security Hardening Checklist

- [ ] **Network isolation** — DGX Spark on client VLAN with VPN-only access
- [ ] **API authentication** — JWT tokens + IP whitelisting
- [ ] **Data encryption at rest** — LUKS full-disk encryption on Spark
- [ ] **Data encryption in transit** — mTLS between all services
- [ ] **Audit logging** — Every query logged with timestamp, user, prompt hash
- [ ] **PII redaction** — Regex + NER-based PII stripping before model processing
- [ ] **Rate limiting** — Prevent data exfiltration via excessive queries
- [ ] **Secure erase** — Protocol for returning/decommissioning Spark
- [ ] **Model output disclaimer** — "This AI output is for reference only. Not legal advice."
- [ ] **Human-in-the-loop** — All high-stakes outputs require lawyer review before action

---

## 13. Appendices

### A. Files Created

| File | Path | Description |
|------|------|-------------|
| **Technical Implementation Plan** | `/Users/macm1/src/hermes-playground/dgx-spark-qwen-enterprise-plan.md` | Original Hermes Plan A — detailed technical spec |
| **Pitch Deck** | `/Users/macm1/src/hermes-playground/pitch-deck-onprem-llm-pakistan.html` | Interactive HTML pitch deck (13 slides) |
| **Merged Plan (this document)** | `/Users/macm1/src/hermes-playground/merged-plan.md` | Comprehensive merged strategic + technical plan |

### B. GitHub Repository

- **URL:** `ClankerJZ/confidential-ai-pakistan` (private)
- **Contents:**
  - `train_qlora.py` — QLoRA fine-tuning script (Unsloth)
  - `quantize_model.py` — 4-bit quantization
  - `download_model.py` — Model download from HuggingFace
  - `docker-compose.yml` — Production deployment stack
  - `rag-service/` — RAG pipeline (ChromaDB, FastAPI, PyMuPDF)
  - `web-ui/` — Client-facing chat interface
  - `data/` — Sample dataset templates (ShareGPT format)
  - `configs/` — vLLM, monitoring, and security configs

### C. Key Commands Cheat Sheet

```bash
# GPU status
watch -n 2 nvidia-smi

# Memory monitoring
htop

# Model inference API test
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "legal-v1",
    "messages": [
      {"role": "user", "content": "Explain the doctrine of precedent under Pakistan legal system."}
    ],
    "temperature": 0.3,
    "max_tokens": 2048
  }'

# Reload LoRA adapter without restart
curl -X POST http://localhost:8000/v1/lora/load \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "legal-v2", "lora_path": "/adapters/legal-v2/final"}'

# Vector DB backup
tar czf rag_backup_$(date +%Y%m%d).tar.gz /rag_data/chroma_db/

# View disk usage
du -sh /models/* /adapters/* /rag_data/*
```

### D. Model Comparison Table

| Model | Params | Context | 4-bit Size | License | Urdu Quality | China Concern |
|-------|:------:|:-------:|:----------:|:-------:|:------------:|:-------------:|
| **Qwen3.6-27B** | 27B | 262K | ~14 GB | Apache 2.0 | Adequate | ✅ Yes (default) |
| **Gemma 3 27B** | 27B | 128K | ~16 GB | Apache 2.0 | Stronger | ❌ No |
| **Llama 4 17B** | 17B | 256K | ~10 GB | Custom (free) | Weak | ❌ No |
| **Aya Expanse 32B** | 32B | 128K | ~18 GB | Apache 2.0 | **Best** | ❌ No |
| **Mistral Small 3.1** | 24B | 128K | ~14 GB | Apache 2.0 | Moderate | ❌ No |

### E. Data Sources Referenced

1. Plan A: Hermes Agent's dgx-spark-qwen-enterprise-plan.md (technical implementation, Python code, Docker Compose, pricing tiers, milestones)
2. Plan B: Claude's due diligence report (hardware benchmarks, two-tier architecture, Urdu strategy, competitor analysis, customs duties, salary data, kill criteria, PDPB status, market intelligence)

---

*This merged plan combines the concrete technical implementation of Plan A (Hermes) with the strategic depth, market intelligence, and risk analysis of Plan B (Claude). The core product is the Pakistani Legal Corpus. The beachhead is Karachi law firms. The technical foundation is Qwen3.6-27B on DGX Spark with QLoRA fine-tuning.*
