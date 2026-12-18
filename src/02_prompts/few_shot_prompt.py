import os
import sys

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_ollama import ChatOllama

"""
1. PromptTemplate -> One plain text string , simple text completion or single block prompts
    (No chat roles)

2. ChatPromptTemplates -> A list of chat messages (system, human, ai) , Modern chatmodel  
    (like chatollama, OpenAI, Gemini) and RAG pipelines.

3. FewShortChatMessagePromptTemplate -> A list of example (human, ai) message pairs. Teaching
    the chatmodel a specific pattern/format by showing examples before real questions.

"""

def main():
    load_dotenv()


    my_examples = [
        {"word" : "happy", "description" : "a smiling face"},
        {"word" : "sad", "description" : "a frowning face"},
        {"word" : "tired", "description" : "a yawning face"},

    ]
    example_prompt = ChatPromptTemplate.from_messages([
        ("human" , "{word}"),
        ("ai","{description}"),
    ])

    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=my_examples
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Describe one feeling as a face. Follow the examples: "),
        few_shot_prompt,
        ("human", "{word}"),
    ])

    text = prompt.format_messages(word = "surprised")    

    model_name = os.getenv("OLLAMA_CHAT_MODEL","mistral")
    base_url = os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

    if not base_url:
        sys.exit("Base URL is not provided")

    model = ChatOllama(model=model_name, base_url=base_url, temperature=0)
    response= model.invoke(text)

    print(f"Answer : {response.content}")

if __name__=="__main__":
    main()