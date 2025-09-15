
!pip install langchain_community langchainhub chromadb langchain langchain-groq

import os
from google.colab import userdata

from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain import hub
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


os.environ['GROQ_API_KEY'] = userdata.get('GROQ')

#  1. Load Website Data

loader = WebBaseLoader(web_paths=["https://www.educosys.com/course/genai"])
docs = loader.load()
print(f"✅ Loaded {len(docs)} documents")


#  2. Split Documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
splits = text_splitter.split_documents(docs)
print(f"✅ Split into {len(splits)} chunks")

 
#  3. Create Vectorstore
 
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings
)
retriever = vectorstore.as_retriever()

 
#  4. Load RAG Prompt
 
prompt = hub.pull("rlm/rag-prompt")

 
#  5. Setup LLM
 
llm = ChatGroq(
    model="llama-3.3-70b-versatile",  
    temperature=0.7
)
 
#  6. Define Helper Function
 
def format_docs(docs):
    return "\n".join(doc.page_content for doc in docs)

 
#  7. Build RAG Chain
 
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

 
#  8. Run Queries
 
print(rag_chain.invoke("Are the recordings of the course available? For how long?"))
print(rag_chain.invoke("Are the testimonials for the course available? Name the students who have shared testimonials"))
print(rag_chain.invoke("Are the certificates for the course provided?"))

 
#  9. Debug: Print Prompt
 
def print_prompt(prompt_text):
    print("🔎 Prompt - ", prompt_text)
    return prompt_text

rag_chain_with_print = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | RunnableLambda(print_prompt)
    | llm
    | StrOutputParser()
)

print(rag_chain_with_print.invoke("Are the certificates for the course provided?"))
