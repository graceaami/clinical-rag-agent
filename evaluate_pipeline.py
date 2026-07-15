import os
import types
import pandas as pd
from tqdm import tqdm
from datasets import Dataset
from dotenv import load_dotenv

# Load all secret API keys securely from the local .env configuration
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.outputs import ChatResult

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# Fetch environment keys loaded by load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Double check that we have all essential credentials
if not all([GROQ_API_KEY, HUGGINGFACEHUB_API_TOKEN, TAVILY_API_KEY]):
    raise ValueError("❌ Missing one or more API keys in your .env file! Please check GROQ_API_KEY, HUGGINGFACEHUB_API_TOKEN, and TAVILY_API_KEY.")

# Set environmental keys for sub-libraries that look for them automatically
os.environ["GROQ_API_KEY"] = GROQ_API_KEY
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACEHUB_API_TOKEN
os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

print("🔄 Mounting RAG pipeline with local Cross-Encoder re-ranking...")
loader = TextLoader("dummy_clinical_guidelines.txt")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# Load biomedical embeddings and keyword retrievers
embedding_model = HuggingFaceEmbeddings(model_name="pritamdeka/S-PubMedBert-MS-MARCO")
vectorstore = Chroma.from_documents(documents=chunks, embedding=embedding_model)

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

# Create ensemble hybrid search
base_ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.5, 0.5]
)

# Incorporate local MiniLM Cross-Encoder to select mathematically optimized top 2 contexts
cross_encoder_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
reranker_compressor = CrossEncoderReranker(model=cross_encoder_model, top_n=2)

re_ranked_retriever = ContextualCompressionRetriever(
    base_compressor=reranker_compressor, 
    base_retriever=base_ensemble_retriever
)

search_tool = TavilySearchResults(max_results=3)

llm = ChatOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    model="llama-3.3-70b-versatile",
    temperature=0.0
)

# Groq LPU API strictly blocks completions where n > 1. 
# This intercepts LangChain's generation call and splits n > 1 requests into sequential n = 1 calls.
original_generate = llm._generate
original_agenerate = llm._agenerate

def patched_generate(self, messages, stop=None, run_manager=None, **kwargs):
    n = kwargs.pop('n', 1)
    if n > 1:
        generations = []
        for _ in range(n):
            res = original_generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            generations.extend(res.generations)
        return ChatResult(generations=generations)
    return original_generate(messages, stop=stop, run_manager=run_manager, **kwargs)

async def patched_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
    n = kwargs.pop('n', 1)
    if n > 1:
        generations = []
        for _ in range(n):
            res = await original_agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
            generations.extend(res.generations)
        return ChatResult(generations=generations)
    return await original_agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)

# Bind the patched methods back using object.__setattr__ to bypass Pydantic model locks
object.__setattr__(llm, "_generate", types.MethodType(patched_generate, llm))
object.__setattr__(llm, "_agenerate", types.MethodType(patched_agenerate, llm))

# Clinical Prompt Config
prompt_template = """
You are a Board Certified Clinical Assistant. 
Use the provided Context from our internal library as your primary source of truth.
If the Context is missing information, you may use 'Search Results' from the internet, but you must preface the answer by saying: "This information was retrieved from external medical resources."
Always cite the source URL provided in the Search Results.
If the context does not explicitly contain the answer and Search Results are empty or unrelated, output 'INSUFFICIENT_DATA'.

Context: {context}
Search Results: {search_results}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(prompt_template)
rag_chain = prompt | llm | StrOutputParser()

print("📊 Processing golden dataset rows...")
df = pd.read_csv("golden_dataset.csv")

queries = []
answers = []
contexts = []
ground_truths = []

for idx, row in tqdm(df.iterrows(), total=len(df)):
    question = row['query']
    ground_truth = row['ground_truth']
    
    # Run high-accuracy re-ranked retrieval
    retrieved_docs = re_ranked_retriever.invoke(question)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # Determine fallback routing based on query categorization
    search_results = ""
    is_local_data_query = row['query_type'] == "local_lookup"
    
    if not is_local_data_query or len(context_text.strip()) < 50:
        context_text = ""  # Prevent document pollution
        search_results = search_tool.invoke(question)
    
    # Run Generation Chain
    answer = rag_chain.invoke({
        "context": context_text, 
        "search_results": search_results, 
        "question": question
    })
    
    queries.append(question)
    answers.append(answer)
    ground_truths.append(ground_truth)
    contexts.append([context_text] if context_text else [str(search_results)])

# Formulate into structured Dataset for Ragas compatibility
eval_dict = {
    "question": queries,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
}
eval_dataset = Dataset.from_dict(eval_dict)

print("\n🤖 Scoring output quality with Ragas criteria (Faithfulness, Relevance)...")
ragas_llm = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embedding_model)

result = evaluate(
    dataset=eval_dataset,
    metrics=[faithfulness, answer_relevancy],
    llm=ragas_llm,
    embeddings=ragas_embeddings
)

# Print final scorecard
print("\n==========================================")
print("🎯 PIPELINE EVALUATION SCORECARD:")
print("==========================================")
print(result)