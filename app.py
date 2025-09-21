from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import ollama
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load CSVs and create embeddings (same as your chatbot)
file1 = r"C:\Users\DELL\Downloads\District_Comparison_Tests.csv"
file2 = r"C:\Users\DELL\Downloads\Parameter_Sensitivity_Tests.csv"
file3 = r"C:\Users\DELL\Downloads\Quick_Demo_Tests.csv"
csv_files = [file1, file2, file3]
documents = []

for file in csv_files:
    df = pd.read_csv(file)
    for _, row in df.iterrows():
        documents.append(" | ".join([str(val) for val in row.values]))

embedder = SentenceTransformer('all-MiniLM-L6-v2')
document_embeddings = embedder.encode(documents)

# Pydantic model for incoming requests
class Question(BaseModel):
    question: str

@app.post("/ask")
def ask_bot_api(data: Question):
    question = data.question
    question_embedding = embedder.encode([question])
    similarities = cosine_similarity(question_embedding, document_embeddings)[0]
    top_indices = similarities.argsort()[-3:][::-1]
    relevant_docs = [documents[i] for i in top_indices]
    context = "\n".join(relevant_docs)

    response = ollama.chat(
        model="llama3.2:latest",
        messages=[
            {"role": "system", "content": f"You are a helpful assistant. Answer ONLY based on this data:\n{context}"},
            {"role": "user", "content": question}
        ]
    )
    
    return {"answer": response['message']['content']}
