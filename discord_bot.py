import os
import discord
from discord.ext import commands
from dotenv import load_dotenv

# Load credentials securely from the .env configuration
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

# 1. Verify Credentials
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")

if not all([GROQ_API_KEY, HUGGINGFACEHUB_API_TOKEN, TAVILY_API_KEY, DISCORD_TOKEN]):
    raise ValueError("❌ Missing API keys in your .env file! Please verify all keys are set.")

os.environ["GROQ_API_KEY"] = GROQ_API_KEY
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACEHUB_API_TOKEN
os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

# 2. Build the Advanced Clinical RAG Engine
print("🔄 Initializing Clinical RAG System (Loading 438MB Brain)...")

loader = TextLoader("dummy_clinical_guidelines.txt")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# Biomedical embeddings & keyword retrievers
embedding_model = HuggingFaceEmbeddings(model_name="pritamdeka/S-PubMedBert-MS-MARCO")
vectorstore = Chroma.from_documents(documents=chunks, embedding=embedding_model)

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

# Create ensemble hybrid search (Vector + Keyword)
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

# Search engine for web fallback
search_tool = TavilySearchResults(max_results=3)

# Chat Model initialization
llm = ChatOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    model="llama-3.3-70b-versatile",
    temperature=0.0
)

# Clinical Prompt Config
prompt_template = """
You are a Board Certified Clinical Assistant. 
Use the provided Context from our internal library as your primary source of truth.
If the Context is missing information, you must use the provided 'Search Results' from the internet. When you do, you must preface the answer by saying: "This information was retrieved from external medical resources."
You must explicitly cite the source URLs provided in the Search Results at the end of your answer as clickable links.
If the context does not explicitly contain the answer and Search Results are empty or unrelated, output 'INSUFFICIENT_DATA'.

Context: {context}
Search Results: {search_results}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(prompt_template)
rag_chain = prompt | llm | StrOutputParser()

# Helper function to parse raw Tavily search results into a clean text block with URLs
def format_tavily_results(raw_results):
    if not raw_results:
        return "No external search results found."
    
    formatted_texts = []
    for idx, result in enumerate(raw_results, 1):
        content = result.get("content", "")
        url = result.get("url", "")
        formatted_texts.append(f"Source [{idx}]:\nContent: {content}\nURL: {url}\n")
    
    return "\n---\n".join(formatted_texts)

print("✅ Clinical RAG Engine Fully Ready!")

# 3. Discord Bot Setup
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

@bot.event
async def on_ready():
    print(f"🟢 SUCCESS: Bot is logged in and live on Discord as {bot.user}")

@bot.command(name="ask")
async def ask(ctx, *, question: str):
    async with ctx.typing():
        try:
            # Query local re-ranked retriever
            retrieved_docs = re_ranked_retriever.invoke(question)
            context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
            
            # Smart Routing: Check if local retrieve has enough relevance
            local_keywords = ["lisinopril", "ramipril", "amlodipine", "hypertension", "blood pressure"]
            is_local_query = any(kw in question.lower() for kw in local_keywords)
            
            search_results_formatted = ""
            if not is_local_query or len(context_text.strip()) < 50:
                context_text = ""  # Prevent weak context pollution
                raw_web_results = search_tool.invoke(question)
                search_results_formatted = format_tavily_results(raw_web_results)
            
            # Execute RAG Generation
            response = rag_chain.invoke({
                "context": context_text,
                "search_results": search_results_formatted,
                "question": question
            })
            
            # Format and send response
            header = "🩺 **Clinical Response:**\n"
            await ctx.reply(f"{header}{response}")
            
        except Exception as e:
            await ctx.reply(f"❌ An error occurred in the clinical pipeline: {str(e)}")

# Run Discord bot
bot.run(DISCORD_TOKEN)