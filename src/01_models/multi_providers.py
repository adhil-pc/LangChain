import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

PROVIDER="ollama"
QUESTION="Say hello in 3 different Languages"

def main():
    load_dotenv()

    provider=PROVIDER.strip().lower()

    print(f'Selected Provider is : {provider}')
    print(f"To Switch, Change 'PROVIDER' to 'google','anthropic', 'openai'")

    if provider=='openai':
        api_key=os.getenv("OPENAI_API_KEY","").strip()
        model_name=os.getenv("OPENAI_MODEL","gpt-4.1-mini")

        if not api_key:
            sys.exit("API KEY is not provided")

        model=ChatOpenAI(model=model_name,api_key=api_key,temperature=0)

    if provider=='google':
        api_key=os.getenv("GEMINI_API_KEY","").strip()
        model_name=os.getenv("GEMINI_MODEL","gemini-3.5-flash-lite")

        if not api_key:
            sys.exit("API KEY is not provided")

        model=ChatGoogleGenerativeAI(model=model_name,api_key=api_key,temperature=0)

    if provider=='anthropic':
        api_key=os.getenv("ANTHROPIC_API_KEY","").strip()
        model_name=os.getenv("ANTHROPIC_MODEL","claude-haiku-4.5-20251001")

        if not api_key:
            sys.exit("API KEY is not provided")

        model=ChatAnthropic(model=model_name,api_key=api_key,temperature=0)

    if provider=='ollama':
        model_name=os.getenv("OLLAMA_CHAT_MODEL","mistral")
        base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")

        if not base_url:
            sys.exit("Base URL is not provided. ")
        model=ChatOllama(model=model_name,base_url=base_url, temperature=0)

    else:
        sys.exit("Provide must be openai/google/anthropic,ollama")

    print(f'Model : {model_name}')
    print(f'Question : {QUESTION}')

    try:
        response=model.invoke(
            [HumanMessage(content=QUESTION)]
        )
    except Exception as e:
        sys.exit(f"Could not get response due to {e}")

    print(f'Answer : {response.content}')


if __name__=="__main__":
    main()