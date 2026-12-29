# 📚 Document RAG Chatbot

Chat with your PDF, PowerPoint and Word files. Answers come with clickable source citations, so you can check where they came from.

🚀 **Live demo:** https://doc-pdf-pptx-rag-chatbot.streamlit.app/

It uses **Retrieval-Augmented Generation (RAG)**: the app first finds the most relevant parts of your documents, then asks Gemini to answer using them.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-4f46e5)
![Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?logo=googlegemini&logoColor=white)

## ✨ Features

- **Ask questions** across up to 3 files (`.pdf`, `.pptx`, `.docx`)
- **Clickable citations** that open the source passage, with supporting sentences highlighted for the latest answer
- **Clear fallback**: if your documents don't have the answer, Gemini answers generally and the reply is labelled
- **Document summaries** using map-reduce
- **Mind maps** of your content
- **PDF spacing check** that retries badly extracted pages and warns you if words are still stuck together

## 🏗️ Architecture

![Architecture](architecture.png)

## ⚙️ How it works

1. Text is extracted from your files
2. It is split into chunks of 500 characters (80 overlap)
3. Chunks are embedded locally with `all-MiniLM-L6-v2`
4. FAISS finds the top 4 matches for your question
5. A relevance gate (threshold 0.35) checks whether they are good enough
6. Gemini writes a grounded answer, or a labelled general one if the documents don't cover it

## 🛠️ Tech stack

Python, Streamlit, Google Gemini API, Sentence Transformers, FAISS, pypdf, python-pptx, python-docx, pytest

## 🚀 Run it locally (Windows PowerShell)

```powershell
git clone https://github.com/divyamangtani27/doc-rag-chatbot.git
cd doc-rag-chatbot
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your key from [Google AI Studio](https://aistudio.google.com/apikey), then start the app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Try it with the files in `sample_docs/`. The first run downloads the embedding model.

## 🧪 Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## 📁 Project structure

```
doc-rag-chatbot/
├── app.py              Streamlit UI
├── src/
│   ├── config.py       Settings
│   ├── loaders.py      PDF, PPTX and DOCX text extraction
│   ├── chunker.py      Text chunking
│   ├── vector_store.py Embeddings and FAISS search
│   ├── rag_engine.py   Retrieval, Gemini answers and fallback
│   ├── summarizer.py   Map-reduce summaries
│   ├── mindmap.py      Mind map generation
│   └── ui_helpers.py   Citations and UI logic
├── tests/              Automated tests
├── sample_docs/        Example files
├── architecture.png
└── requirements.txt
```

Settings such as chunk size and model names are in `src/config.py`.

## 🔒 Privacy

Embeddings are created on your computer, but text from your documents is sent to the Gemini API to generate answers, summaries and mind maps. Avoid uploading confidential files.

## ⚠️ Limitations

- Scanned or image-only PDFs are not supported (no OCR)
- Some PDFs may still extract with missing spaces
- AI answers can be wrong, so check the cited source

## 🚧 Future improvements

- Streaming answers
- UI polish and screenshots
- Online deployment


## 👩‍💻 About Me

### Divya Mangtani

- 🎓 B.Tech in Artificial Intelligence and Machine Learning
- 🏫 Symbiosis Institute of Technology, Pune (2025–29)
- 🤖 Built this RAG chatbot to chat with PDF, PowerPoint and Word files
- 🔗 GitHub: [divyamangtani27](https://github.com/divyamangtani27)
