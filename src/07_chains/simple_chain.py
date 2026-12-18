import os
import sys

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def main():
    load_dotenv()
    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:/11434")

    if not base_url:
        sys.exit("Base URL is not provided.")

    prompt=ChatPromptTemplate([
        ("system","you are a patient python tutor. Answer in one sentence."),
        ("human","Explain {topic}."),
    ])
    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)

    chain = prompt | model | StrOutputParser()

    print("Lesson : Simple Chain")
    ans =chain.invoke({"topic":"a fucnction"})
    print(f'Answer is:{ans}')
    
if __name__=="__main__":
    main()
 