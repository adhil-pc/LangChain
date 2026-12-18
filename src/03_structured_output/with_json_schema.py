import os
import sys

from dotenv import load_dotenv
from langchain_ollama import ChatOllama


def main():
    schema = {
        "title" : "GlossaryEntry",
        "description" : "One programming term explained for beginner",
        "type" : "object",
        "properties" : {
            "term" : {"type": "string", "description" : "The term itself without explanation."},
            "definition" : {"type" : "string", "description" : "A one-sentenced definition"},
        },
        "required" : ["term", "definition"]
    }

    print("Lesson : Structured output with a JSON schema")
    print("Required Feilds : ",schema['required'])

    load_dotenv()

    model_name = os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11343")

    if not base_url:
        sys.exit("Base URL is not provided")

    model = ChatOllama(model=model_name, base_url=base_url, temperature=0)

    structured_model = model.with_structured_output(schema)
    entry = structured_model.invoke("Brief idea on the term Agentic AI.")

    print("Result Typer:", type(entry).__name__)
    print("Term:", entry['term'])
    print("Definition: ",entry['definition'])

if __name__=="__main__":
    main()