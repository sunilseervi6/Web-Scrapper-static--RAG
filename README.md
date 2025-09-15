# 🕸️ Web Scraper for static sites - RAG using LangChain + Groq (Colab Version)

This project demonstrates a **Retrieval Augmented Generation (RAG)** pipeline that scrapes website content and answers questions using **Groq LLMs**.

---
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Ppz37ajt1Is-MWnIpWSTndiVjEP3tTKT?usp=sharing)



## 📌 Features
- 🌐 Web scraping with **LangChain WebBaseLoader**  
- 📄 Text chunking and preprocessing  
- 🔎 Semantic search with **ChromaDB** + HuggingFace embeddings  
- 🧠 Question answering using **RAG pipeline**  
- ⚡ Powered by **Groq LLMs (Llama 3.3 70B Versatile)**  

---


## 🚀 Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).  
2. Upload the file **`rag_webscraper.py`** into Colab.  
3. Make sure you have your **Groq API key**.  
   - In Colab, set it as:
     ```python
     from google.colab import userdata
     import os
     os.environ['GROQ_API_KEY'] = userdata.get('GROQ')
     ```


---

## 🧪 Example Queries
the website :https://www.educosys.com/course/genai
Once running, you can ask:
- `Are the recordings of the course available? For how long?`  
- `Are the testimonials for the course available?`  
- `Are the certificates for the course provided?`  

---

## 📌 Notes
- This script is **optimized for Google Colab** (uses `!pip install` inside).  
- Works best with **static websites**. For dynamic sites (React/Angular), replace `WebBaseLoader` with `PlaywrightLoader`.  
- Uses **HuggingFace sentence-transformers/all-MiniLM-L6-v2** for embeddings.  

---

