import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

def main():
    load_dotenv()

    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided.")
    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)

    first_call=[HumanMessage(content="My name is Melva")]
    second_call=[HumanMessage(content="What is my name again??")]

    print("Lesson: Conversation without history")
    print("Call 1 sends:",first_call[0].content)
    print("call 1 reply:", model.invoke(first_call).content)
    print("call 2 sends:", second_call[0].content)
    print("Call 2 reply:",model.invoke(second_call).content)
    print("Call 2 does not include the name from call 1")

if __name__=="__main__":
    main()