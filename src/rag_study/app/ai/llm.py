from functools import cache




from langchain_openai import ChatOpenAI

from rag_study.app.config import get_settings




@cache
def get_llm():
    llm = ChatOpenAI(
            model=get_settings().chat_model, 
            api_key=get_settings().aiai_api_key,
            base_url="https://api.aiai.by/v1",  
            timeout=20,
            max_retries=0
        )
    return llm
    