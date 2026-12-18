import os
import sys

from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_ollama import ChatOllama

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
        ("system","you are a patient tutor. Use only this and previous session history. Answer in one sentence"),
        MessagesPlaceholder("history"),
        ("user","{question}")
    ])

    chain = prompt | model | StrOutputParser()

    #Changing the session id returns a different history object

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

    print("Lesson : Session based memory")
    student_1= {"configurable":{"session_id":"student-1"}}
    student_2={"configurable":{"session_id":"student-2"}}

    print("student-1:", with_history.invoke(
        {"question":"My favourite color is blue"},
        config=student_1
    ))
    print("student-1",with_history.invoke(
        {"question":"What is my favourite color??"},
        config=student_1
    ))

    print("student-2",with_history.invoke(
        {"question":"My favourite color is green."},
        config=student_2
    ))
    print("student-2",with_history.invoke(
        {"question":"What is my favourite color??"},
        config=student_2
    ))


    print("studednt-1 messages:",len(get_history("student-1").messages))
    print("student-2 messages:",len(get_history("student-2").messages))
    print("Theis histories are cleared when the program exits.")

if __name__=="__main__":
    main()