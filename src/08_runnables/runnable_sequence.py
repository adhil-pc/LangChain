import os
import sys

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableSequence
from dotenv import load_dotenv

def main():
    load_dotenv()
    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:/11434")

    if not base_url:
        sys.exit("Base URL is not provided.")


    prompt = ChatPromptTemplate.from_messages([
        ("human","Explain {topic} to a beginner in one sentence."),
    ])

    model=ChatOllama(model=model_name, base_url=base_url, temperature =0)
    parser=StrOutputParser()

    #These Steps execute in this order; fill the prompt, call the model , then read the text
    sequence = RunnableSequence(prompt, model, parser)

    #The | pipe operator is the short way to build the same RunnableSequence
    piped= prompt | model | parser

    from_sequence=sequence.invoke({"topic":"RAG"})
    from_piped=piped.invoke({"topic":"RAG"})

    print("Lesson : Runnable Sequence")
    print("RunnableSequrnce(...) and the | (pipe) operator build the same kind of sequence.")
    print("RunnableSequence Class:",type(sequence).__name__)
    print("| Operator Class:", type(piped).__name__)
    print("Input: {'topic':'RAG} ")
    print("Output From Sequence:", from_sequence)
    print()
    print("-"*30)
    print("Output From Pipe | :", from_piped)


if __name__=="__main__":
    main()