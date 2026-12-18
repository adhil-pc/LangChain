import os
import sys
from typing import Literal

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError

class StudyNote(BaseModel):
    topic : str=Field(description="Topic name in a few words.")
    summary : str=Field(description="Summary in one sentence.")
    difficulty : Literal["beginner","intermediate","advanced"] = Field(description="Difficulty level.")


def main():
    print("Lesson : Structured Output with pydantic")

    # Local check only. difficulty must be beginner, intermediate or advcanced
    note = StudyNote(
        topic="variables",
        summary="A vaeiuables stores a value",
        difficulty="beginner"
    )

    print("Valid note:", note.topic, note.difficulty)
    try:
        StudyNote(
            topic="Variables",
            summary="A Variables stores a value",
            difficulty="expert"
        )
    except ValidationError:
        print("Pydantic rejjected an invalid difficulty level.")