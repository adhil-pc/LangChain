import os
import sys

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from dotenv import load_dotenv

def as_quiz_input(definiton):
    """The second prompt reads a dict key named definiton."""

    return {"definition": definiton}

def main():
    load_dotenv()
    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:/11434")

    if not base_url:
        sys.exit("Base URL is not provided.")

    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)
    parser=StrOutputParser()

    define_prompt=ChatPromptTemplate.from_messages([
        ("human","Define {topic} for a beginner about in one sentence. ")
    ])


    quiz_prompt = ChatPromptTemplate.from_messages([
        ("human","write one to three short quiz question about this definition : {definition}"),

    ])

    pipeline = define_prompt | model | parser | as_quiz_input | quiz_prompt | model | parser

    quiz = pipeline.invoke({"topic":"RAG"})

    print("Lesson : Sequential Chain")
    print("Quiz question : ", quiz)

if __name__=="__main__":
    main()