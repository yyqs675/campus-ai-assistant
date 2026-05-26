# Campus AI Assistant

A simple open-source RAG-based campus question answering assistant.

This project allows users to ask questions about university services such as registration, IT support, student ID cards, library services, and international student support. It retrieves relevant information from local university documents and generates answers using an LLM.

## Features

- RAG-based question answering
- Local knowledge base
- Streamlit web interface
- ChromaDB vector database
- OpenAI API integration
- Support for TXT and PDF documents
- Source-aware answers
- Easy to extend

## Tech Stack

- Python
- Streamlit
- OpenAI API
- ChromaDB
- pypdf
- python-dotenv

## Project Structure

```text
campus-ai-assistant/
│
├── app.py
├── ingest.py
├── rag.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── LICENSE
│
├── data/
│   └── raw/
│       └── sample_school_info.txt
│
└── chroma_db/