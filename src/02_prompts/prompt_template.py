import os
import sys

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
"""We use PromptTemplate in Lang Chain so we don't have to rewrite or manually fromat prompt
strings every time new data(like a user's question, documnet chunks, or chat history) arrives
"""


from langchain_ollama import ChatOllama

def main():
    prompt = PromptTemplate.from_template("Explain {topic} to a beginner in one sentence. ")
    text = prompt.format(topic="Python")


    print("Lesson : Prompt Template")
    print(f"Formatted Prompt : {text}")

    load_dotenv()

    model_name = os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url = os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided. Please provide them for further proceedings.")
    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)
    response=model.invoke(text)


    print(f'Answer : {response.content}')

if __name__=="__main__":
    main()

     