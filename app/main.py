from openai import OpenAI
import os
from pathlib import Path
import psycopg
from pgvector.psycopg import register_vector
from pgvector import Vector

from dotenv import load_dotenv
import sys
load_dotenv()

EMBEDDING_MODEL="nemotron-3.5-embed-1b"
DIMENSIONS=2048
DATABASE_URL = os.environ["DATABASE_URL"]

BASE_DIR=Path(__file__).resolve().parent.parent

def embed(texts:list[str]) -> list[list[float]]:

    if not texts:
        return []

    with OpenAI(
        api_key=os.environ["AIAI_API_KEY"],
        base_url="https://api.aiai.by/v1",
        timeout=60.0,
        ) as client:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
            dimensions=DIMENSIONS, 
        )

    return [item.embedding for item in response.data]


def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    document_texts = [doc.read_text() for doc in paths]
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks(
                id SERIAL PRIMARY KEY NOT NULL,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL
            )
        """)

        register_vector(conn)

    
        vectors = embed(texts=document_texts)

        for text,vector in zip(document_texts,vectors):
            conn.execute("""
                INSERT INTO chunks (content,embedding)
                VALUES(%s, %s)

                """,(text,Vector(vector)))


def search(question: str,top_k:int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(embed([question])[0])

        return conn.execute(f"""

            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,(question_vector,top_k)).fetchall()



def main():
    if "index" in sys.argv:
        index_documents()
        print("documents are successfully indexed")
        return

    while True:
        question = input('Введите запрос: ')

        top_k = 3
        
        for id, content,distance in search(question=question,top_k=top_k):
            print(f'id: {id}, расстояние: {distance}')
            print(content)
            print("-------------------------------------------")


if __name__ == '__main__':
    main()
    

