import os
import sys
from typing import Literal

import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from pydantic import BaseModel, Field, ValidationError

""" A pydantic BaseModel is a data blueprint (schema) in python that defines what field your data
should have and what data types those fields must be -- and automatically checks and converts
incomingh data to match.
"""

class StudyNote(BaseModel):
    topic: str = Field(description="Topic name in a few words.")
    summary: str = Field(description= "One sentence a beginner can understand.")
    difficulty : Literal['beginner', 'intermediate', 'advanced'] = Field(description= "How hard is this for a new programmer??")

def main():
    # note = StudyNote(
    #     topic= "variables in python",
    #     summary= "A variable stores a value",
    #     difficulty= "beginner"
    # )

    # print(f"Valid Note: {note.topic} | {note.difficulty} ")

    # try:
    #     note = StudyNote(
    #         topic= "variables in python",
    #         summary= "A variable stores a value",
    #         difficulty= "expert"
    #     )
    # except ValidationError:
    #     print("Pydantic rejects an invalid difficulty level.")        

    load_dotenv()

    model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided.")

    model=ChatOllama(model=model_name, base_url=base_url, temperature=0)

    structured_output=model.with_structured_output(StudyNote)
    result=structured_output.invoke("Explain agentic AI for beginner")

    print("Result Type:",type(result).__name__)
    print("topic:",result.topic)
    print("summary:",result.summary)
    print("difficulty:",result.difficulty)


if __name__=="__main__":
    main()