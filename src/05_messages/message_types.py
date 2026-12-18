import os
import sys

from dotenv import load_dotenv

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama

def main():
    system_message=SystemMessage(
        content="You are a patient python tutor. Answer in one sentence."
    )
    human_message=HumanMessage(
        content="What is an Agentic AI"
    )

    print("Lesson: Message Types")
    print(system_message.type + ":" , system_message.content)
    print(human_message.type + ":", human_message.content)

    load_dotenv()

    model_name=os.getenv("OLLAMA_CHAT_MODEL", "mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided.")
    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)
    response=model.invoke([system_message,human_message])

    print(response.type + ":", response.content)

if __name__=="__main__":
    main()
