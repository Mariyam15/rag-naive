# Naive RAG with FAISS

This project is a basic Retrieval-Augmented Generation (RAG) system. It answers questions from PDF documents.

## Approach
1. **Load:** read each PDF page by page with `pypdf`.
2. **Chunk:** split the text into chunks of 200 words with 40 words of overlap.
3. **Embed and index:** convert chunks to vectors with `all-MiniLM-L6-v2` and store them in a FAISS index.
4. **Retrieve:** embed the question and take the top 3 most similar chunks (cosine similarity).
5. **Generate:** send the chunks and the question to Llama 3.3 (via the Groq API) to write the answer.

## Dependencies
Python 3.9+ and the packages in `requirements.txt`: pypdf, sentence-transformers, faiss-cpu, groq.

## Setup
```
git clone <this-repo-url>
cd rag-naive-faiss
pip install -r requirements.txt
```
1. Put one or more PDF files in the `data/` folder.
2. Get a free API key from https://console.groq.com and set it:
   - Windows: `set GROQ_API_KEY=your_key`
   - Mac/Linux/Colab: `export GROQ_API_KEY=your_key` (in Colab: `os.environ["GROQ_API_KEY"] = "your_key"`)

## Run
```
python naive_rag.py
```
Type a question. The program prints the retrieved chunks and then the answer. Type `quit` to stop.

## Document collection
7 things

## Sample output
<img width="668" height="342" alt="image" src="https://github.com/user-attachments/assets/cd0e0016-1cf9-4be3-ae6f-17c5ac161fbc" />

## Limitation
Naive RAG only uses vector similarity, so it can miss exact keywords such as names or section numbers. See the hybrid RAG repository for a fix.
