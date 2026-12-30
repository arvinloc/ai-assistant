from openai import OpenAI

client = OpenAI(
    base_url="https://api.aiai.by/v1",
    api_key="sk-aiai-ObFVxLuIGBqs9eXSXE34nM6ND9XzWw9hum-TRw5rjtQ",
)

stream = client.chat.completions.create(
    model="nemotron-3.5-lightning",
    messages=[{"role": "user", "content": "Привет!, какая ты модель и что ты умеешь?"}],
    stream=True,
    temperature=0.1,
)

for chunk in stream:
    content = chunk.choices[0].delta.content
    if content:
        print(content, end="", flush=True)

