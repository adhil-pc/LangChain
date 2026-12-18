import os 
import sys

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

def main():
    load_dotenv()
    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:/11434")

    if not base_url:
        sys.exit("Base URL is not provided.")

    parser = JsonOutputParser()
    prompt=ChatPromptTemplate.from_messages([
        ("system", "Reply with JSON only. Use the key terms and definitons. \n {format_instructions}"),
        ("human", "Create a glossary entry for {topic}"),
    ])

    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)
    chain = prompt | model | parser

    result = chain.invoke({"topic":"Kerala",
                           "format_instructions":parser.get_format_instructions(),})

    print("Lesson : Chain with output parser")
    print("Parsed Rersult :", result)

    # print("-" *24)
    # print(parser.get_format_instructions())
    # print("-"*24)

if __name__=="__main__":
    main()