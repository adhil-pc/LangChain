import os
import sys

from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage,HumanMessage,SystemMessage

from dotenv import load_dotenv

def main():
    load_dotenv()

    history=[]
    history.append(SystemMessage(content="You are a patient python tutor."))
    history.append(HumanMessage(content="My name is Melva"))
    history.append(AIMessage(content="Hy Melva, How cam i help you?"))

    print("Lesson: Message History")
    print("Stored Messages: ",len(history))
    for message in history:
        print(message.type + ":", message.content)

    print("This list is cleared when the program exists.")

if __name__=="__main__":
    main()