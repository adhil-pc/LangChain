import os
import sys

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_ollama import ChatOllama

from dotenv import load_dotenv
import warnings
warnings.filterwarnings("ignore")

def main():
    load_dotenv()
    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided.")
    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)
    prompt=ChatPromptTemplate([
        ("system","you are a patient pythin tutor. Use the conversation history. Answer in one sentence"),
        MessagesPlaceholder("history"),
        ("human","{question}")
    ])
    chain = prompt | model | StrOutputParser()

    histories = {}

    def get_history(session_id):
        if session_id not in histories:
            histories[session_id]=InMemoryChatMessageHistory()
        return histories[session_id]

    with_history = RunnableWithMessageHistory(
        chain,
        get_history,
        input_messages_key="question",
        history_messages_key="history"
    )

    config = {"configurable" : {"session_id":"demo"}}

    print("Lesson : Conversation with history")
    first = with_history.invoke({"question":"My name is Adhil"}, config=config)
    print(f'Fisrt Answer:{first}')

    second = with_history.invoke({"question":"What is my name again??"}, config=config)
    print(f'Second Answer:{second}')

    saved = get_history("demo").messages
    print("Stored messages:",len(saved))
    for message in saved:
        print(message.type, ":", message.content)
    print("he History is cleared when the program exits.")

if __name__=="__main__":
    main()

    