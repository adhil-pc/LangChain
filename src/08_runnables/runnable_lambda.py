import os
import sys

from langchain_core.runnables import RunnableLambda

def label_topic(topic):
    """Trim the topic and add a short label"""

    return "Lesson Topic :" + topic.strip()

def main():
    label=RunnableLambda(label_topic)
    raw_topic="  Dictionaries  "

    print("Lesson : Runnable Lamda")
    print("Input:",repr(raw_topic))
    print("Output:",label.invoke(raw_topic))
if __name__=="__main__":
    main()