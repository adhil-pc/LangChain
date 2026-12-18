import os
import sys

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

def main():
    summary="The student's name is Melva. Melva is learning python loops."
    question="What is my name??, and what am i learning?"

    prompt=ChatPromptTemplate([
        ("system","You are a tutor helping the user. Use this summary of older messages "
        "about the user (treat 'the student' as 'you'/the user):\n{summary}",),
        ("human","{question}"),
    ])

    messages=prompt.format_messages(summary=summary, question=question)

    print("Lesson : Summary Memory")
    print("Stored Summary:",summary)
    print("Recent messages: None. The older messages were replaced by the summary.")
    for message in messages:
        print(" ", message.type + ":", message.content)


    load_dotenv()
    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided.")\

    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)
    response=model.invoke(messages)
    print("Answer : ", response.content)

if __name__=="__main__":
    main()