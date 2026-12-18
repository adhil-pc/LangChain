import os
import sys

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

def main():
    prompt = ChatPromptTemplate.from_messages([
        ("system", "you are a patient python tutor, answer in one sentence"),
        ("human", "Explain {topic}"),
    ])

    messages = prompt.format_messages(topic = "Why Python?")

    for message in messages:
        print(message.type + ":" , message.content)

    load_dotenv()

    model_name = os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url = os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided. Please provide them for further proceedings.")
    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)
    response=model.invoke(messages)


    print(f'Answer : {response.content}')

if __name__=="__main__":
    main()

      