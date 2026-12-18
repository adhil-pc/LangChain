import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


def main():
    load_dotenv()

    parser = StrOutputParser()
    sample = AIMessage(content="A variable stores a value")

    # print("Lesson: String Output Parser")
    # print("Parsed Sample:", parser.invoke(sample))

    model_name = os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided.")

    #The | (pipe) operator runs the prompt, then the model then the parser
    prompt = ChatPromptTemplate([
        ("system","You are a patient python tutot. Answer in one sentence"),
        ("human","{question}"),
    ])

    model = ChatOllama(model=model_name, base_url=base_url, temperature=0)

    chain = prompt | model | parser
    print("chain result:", chain.invoke({"question":"What is a variable?"}))

if __name__=="__main__":
    main()