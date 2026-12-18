from langchain_core.messages import AIMessage,HumanMessage,SystemMessage, trim_messages

def main():
    messages=[
        SystemMessage(content="You are a patient python tutor."),
        HumanMessage(content="Hy my name is Melva"),
        AIMessage(content="Hy Melva, what can i do for you?"),
        HumanMessage(content="Im learning about Python loops."),
        AIMessage(content="That's really good, A loop repeats a block of code."),
        HumanMessage(content="What should i practice next??")
    ]
    trimmed = trim_messages(
        messages,
        max_tokens=4,
        token_counter=len,
        strategy="last",
        start_on="human",
        include_system=True,
    )

    print("Lesson : Trimmed message history")
    print("Original messages: ",len(messages))

    for message in messages:
        print(" ",message.type + ":", message.content)
    print("Trimmed messages:", len(trimmed))


    for message in trimmed:
        print(" ",message.type + ":", message.content)
    print("Trimming limits how much history should be sent to the model")
    print("This demo counts messages, not real tokens, because toke_counter is len.")

if __name__=="__main__":
    main()