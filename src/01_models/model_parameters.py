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
        sys.exit("BASE URL is not provided, please provide them !!!")

    prompt=[HumanMessage(content="Explain a python list in short.")]

    focused = ChatOllama(model=model_name, base_url=base_url, temperature=0, max_tokens=50)
    creative = ChatOllama(model=model_name, base_url=base_url, temperature=0.9, max_tokens=50)

    print(f"Model : {model_name}, Temperature = 0, Max Tokens = 50")
    print(focused.invoke(prompt).content)

    print(f"Model : {model_name},Temperature = 0.9, Max Tokens = 50")
    print(creative.invoke(prompt).content)

if __name__=="__main__":
    main()