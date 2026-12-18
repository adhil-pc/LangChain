import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage 
""" langchain.core Holds the foundational bhuilding block that works with any model(Ollama, Gemini, OpenAI)"""
from langchain_ollama import ChatOllama

def main():
    load_dotenv()

    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL does not exist here, Give a URL for further proceeding.")

    llm = ChatOllama(model=model_name, base_url=base_url, temperature=0)

    response = llm.invoke([
        SystemMessage(content= "You are a patient python tutor. Answer in one short sentence."),
        HumanMessage(content= "What is a variable in Python? ")
    ])
    """ LLM Invoke sends your prompt (or list of messages) to the model, waits fot it to finish 
    generating, and returns the complete response in one go.
    """

    print(f'Model : {model_name}')
    print(f'Answer : {response.content}')


if __name__=="__main__":
    main()
    