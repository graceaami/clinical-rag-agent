import os
from dotenv import load_dotenv

# Load credentials securely from the .env configuration
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Retrieve API keys from .env instead of hardcoding them
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not all([GROQ_API_KEY, HUGGINGFACEHUB_API_TOKEN]):
    raise ValueError("❌ Missing API keys in your .env file! Please verify GROQ_API_KEY and HUGGINGFACEHUB_API_TOKEN.")

os.environ["GROQ_API_KEY"] = GROQ_API_KEY
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACEHUB_API_TOKEN

# Load local clinical manuals
print("🔄 Mounting medical document indexes...")
loader = TextLoader("dummy_clinical_guidelines.txt")
documents = loader.load()

# Split guidelines into clean, manageable text passages
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# Load specialized biomedical PubMed embeddings and index the guidelines
embedding_model = HuggingFaceEmbeddings(model_name="pritamdeka/S-PubMedBert-MS-MARCO")
vectorstore = Chroma.from_documents(documents=chunks, embedding=embedding_model)

# Set up dense semantic search and sparse lexical keyword search
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 2

# Create hybrid ensemble search
ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.5, 0.5]
)

# Connect to the ultra-fast Llama-3 LPU inference engine
llm = ChatOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    model="llama-3.3-70b-versatile",
    temperature=0.0
)

# Build clinical prompt engineering with explicit grounded safety controls
prompt_template = """
You are a Board Certified Clinical Assistant. 
Analyze the provided Context carefully. It is your only trusted source of truth.
If the Context is missing information or unrelated to the patient's medical question, you must answer with 'INSUFFICIENT_DATA'. Do not attempt to make up details.

Context: {context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(prompt_template)

# Build executable RAG chain pipeline
rag_chain = prompt | llm | StrOutputParser()

def ask_clinical_query(question: str):
    """
    Invokes the hybrid search index and generates a grounded clinical response.
    """
    # Run hybrid document retrieval
    retrieved_docs = ensemble_retriever.invoke(question)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # Run generation
    response = rag_chain.invoke({"context": context_text, "question": question})
    return response

if __name__ == "__main__":
    test_query = "What is the recommended starting dosage of Lisinopril for an adult?"
    print(f"\n❓ Question: {test_query}")
    answer = ask_clinical_query(test_query)
    print(f"🩺 Clinical Answer:\n{answer}\n")