import os
import sys

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage

def main():
    load_dotenv()

    summary = "The Student name is Elva."
    recent_messages=[
        HumanMessage(content="I want to practice loops."),
        AIMessage(content="We can write a loop that prints the number 1 to 3.")
    ]
    question="Using my name, give me one practice question about loop."
    prompt=ChatPromptTemplate([
        ("system","Summary of older messages:\n{summary}"),
        MessagesPlaceholder("recent_messages"),
        ("human","{question}"),
    ])

    messages= prompt.format_messages(
        summary=summary,
        recent_messages=recent_messages,
        question=question
    )

    print("Lesson : Hybrid Memory")
    print("Stored Summary:",summary)
    print("Recent Messages:")
    for message in recent_messages:
        print(message.type + ":", message.content)

    print("Prompt sent to the model:")
    for message in messages:
        print(message.type + ":", message.content)

    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided.")

    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)
    response=model.invoke(messages)  
    print("Answer: ", response.content) 

if __name__=="__main__":
    main()
