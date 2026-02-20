import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Qdrant
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# 1️⃣ Load PDF
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

# 2️⃣ Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
docs = text_splitter.split_documents(documents)

# 3️⃣ Embedding Model (Local – Free)
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4️⃣ Store in Qdrant Cloud
vector_store = Qdrant.from_documents(
    docs,
    embedding,
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    collection_name="pdf_collection"
)

retriever = vector_store.as_retriever()

# 5️⃣ Groq LLM (FREE 🔥)
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama3-8b-8192",
    temperature=0
)

# 6️⃣ RAG Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# 7️⃣ Ask Question
query = input("\nAsk your question: ")
response = qa_chain.run(query)

print("\nFinal Answer:\n")
print(response)