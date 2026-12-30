from openai import OpenAI

client = OpenAI(
    base_url="https://api.aiai.by/v1",
    api_key="sk-aiai-ObFVxLuIGBqs9eXSXE34nM6ND9XzWw9hum-TRw5rjtQ",
)


response = client.embeddings.create(
    model="nemotron-3.5-embed-1b",
    input="RAG — это генерация с расширенным поиском.",
)

embedding = response.data[0].embedding
print(f"Размерность вектора: {len(embedding)}")
print(embedding[:5]) 