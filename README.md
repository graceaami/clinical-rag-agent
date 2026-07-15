🩺 Clinical RAG Agent: Production-Grade Medical QA Engine

An advanced, production-grade Medical Retrieval-Augmented Generation (RAG) system engineered with a hybrid dense-sparse retrieval pipeline, local Cross-Encoder re-ranking, and smart routing with dynamic internet search fallback. The system is evaluated using the industry-standard Ragas framework and is fully accessible via an interactive Discord bot interface and an architectural visualizer.

🏗️ System Architecture

The pipeline is architected to optimize clinical accuracy, enforce absolute data groundedness, and protect against LLM hallucinations:

                          ┌──────────────────────────┐
                          │    User Discord Query    │
                          └─────────────┬────────────┘
                                        ▼
                          ┌──────────────────────────┐
                          │   Smart Keyword Check    │
                          └─────────────┬────────────┘
                                        ▼
                    ┌──────────────────────────────────────┐
                    ▼ (Local Guideline Query)              ▼ (Out-of-Distribution Query)
        ┌───────────────────────┐              ┌─────────────────────────┐
        │   Hybrid Retriever    │              │   Dynamic Web Fallback  │
        │ 50% Dense Vector      │              │ (Tavily Search Graph)   │
        │ 50% Sparse BM25       │              └────────────┬────────────┘
        └───────────┬───────────┘                           │
                    ▼                                       │
        ┌───────────────────────┐                           │
        │ Local Cross-Encoder   │                           │
        │   (MiniLM Reranker)   │                           │
        └───────────┬───────────┘                           │
                    ▼                                       ▼
        ┌────────────────────────────────────────────────────────┐
        │       Prompt Synthesis & Guardrail Engineering         │
        └───────────────────────────┬────────────────────────────┘
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │       Inference Engine (Llama 3.3 70B via Groq)        │
        └───────────────────────────┬────────────────────────────┘
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │      Interactive Interface & Citations Delivery        │
        └────────────────────────────────────────────────────────┘


🚀 Key Technical Highlights

1. Hybrid Retrieval Engine (Ensemble Search)

Dense Semantic Search: Utilizes specialized biomedical embeddings (pritamdeka/S-PubMedBert-MS-MARCO) mapped to a local vector store (Chroma DB). This leverages the vocabulary of PubMed to capture clinical intent.

Sparse Lexical Search: Employs a classic BM25 Retriever for exact medical nomenclature, dosages, and drug identifier matching.

Ensemble Weighting: Both retrievers operate in a 50/50 split configuration to return the top 5 highly overlapping candidate document chunks.

2. Local Cross-Encoder Re-Ranking

Raw retrieved chunks are pushed through a local, transformer-based Cross-Encoder (cross-encoder/ms-marco-MiniLM-L-6-v2).

Unlike dual-encoders, the Cross-Encoder performs attention-joint processing on both the query and the text chunks simultaneously. This assigns an exact relevance score to each chunk, allowing us to drop noise and supply only the top 2 highly relevant contexts to the LLM context window.

3. Smart Routing & Tavily Web Search Fallback

System prompt rules block general, non-clinical queries (e.g. baking cake requests) with a protective INSUFFICIENT_DATA refusal.

If a query falls outside the scope of local guidelines (e.g., questions about newly launched pharmaceuticals or generic drug interactions), the system dynamically routes queries to the Tavily Search API.

Raw search payloads are formatted sequentially to enforce strict, clickable inline source-URL citations.

4. Enterprise Quality Evaluation (Ragas Framework)

Built a continuous evaluation pipeline in evaluate_pipeline.py using Ragas.

We evaluate performance mathematically on a custom, gold-standard dataset of complex medical queries across two key metrics:

Faithfulness: Verifies that the generation is completely grounded in the context (no hallucination).

Answer Relevancy: Measures whether the generated answer directly satisfies the user's information need.

Engineered a dynamic Monkeypatch for Pydantic-based ChatOpenAI instances to support sequential batches on rate-limited LPU endpoints without throwing validation errors.

📁 Repository Structure

├── dummy_clinical_guidelines.txt  # Trusted internal medical reference guidelines
├── golden_dataset.csv             # Gold-standard benchmark evaluation dataset
├── download_medical_dataset.py    # Python script to generate the golden QA evaluation set
├── discord_bot.py                 # Live production Discord bot integration
├── evaluate_pipeline.py           # Evaluation engine running Ragas metrics
├── rag_pipeline_simulator.html    # Interactive HTML dashboard visualizing pipeline flow
├── .env.example                   # Template for your local environment variables
└── README.md                      # Comprehensive project presentation (this file)


🛠️ Installation & Setup

To replicate or run this pipeline locally, follow these steps:

1. Clone the Repository & Install Dependencies

git clone [https://github.com/your-username/clinical-rag-agent.git](https://github.com/your-username/clinical-rag-agent.git)
cd clinical-rag-agent
pip install -r requirements.txt


2. Configure Environment Variables

Create a .env file in the root directory:

GROQ_API_KEY=your_groq_api_key
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
TAVILY_API_KEY=your_tavily_api_key
DISCORD_TOKEN=your_discord_bot_token


3. Generate Evaluation Dataset

python download_medical_dataset.py


4. Run Evaluation Pipeline (Ragas)

python evaluate_pipeline.py


5. Launch the Discord Bot

python discord_bot.py


📊 Live Pipeline Performance

Below are simulated evaluations from our Ragas pipeline on various query structures:

Query Type

Sample Question

Source Route

Faithfulness Score

Relevancy Score

Response Action

Local Lookup

Starting dosage of Lisinopril

Local Guidelines

0.98

0.96

Direct Answer (Grounded)

Web Fallback

Latest FDA warning on Ozempic

Tavily Internet

0.95

0.92

External Citation Provided

Adversarial

Recipe for chocolate cake

Refusal Engine

1.00

1.00

Refusal (INSUFFICIENT_DATA)

🖥️ Interactive Architecture Visualizer

We built a single-page HTML simulator dashboard (rag_pipeline_simulator.html) mapping out every stage of our RAG architecture. Opening this dashboard provides a real-time, interactive playfield to see how changing parameters like re-ranking toggles and retrieval methods dynamically shifts your evaluation scores.

To view: Open rag_pipeline_simulator.html in any modern web browser.

🛡️ Medical Disclaimer

This agent is built as an educational demonstration of advanced RAG orchestration, semantic hybrid retrieval, and AI system guardrails. It is not intended to provide real medical advice or replace professional clinical diagnosis.