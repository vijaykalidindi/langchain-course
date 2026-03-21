import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama


def main():
    print("Hello from langchain-course!")
    load_dotenv()
    # print(os.getenv("OPENAI_API_KEY"))
    # print(os.getenv("ANTHROPIC_API_KEY"))

    information = """
    Sachin Ramesh Tendulkar ( born 24 April 1973) is an Indian former international cricketer who captained the Indian national team. Often dubbed the "God of Cricket" in India, he is widely regarded as one of the greatest cricketers of all time. He holds several world records, including being the all-time highest run-scorer in international cricket, receiving the most player of the match awards in international cricket, and being the only batsman to score 100 international centuries. Tendulkar was a Member of Parliament, Rajya Sabha by presidential nomination from 2012 to 2018.

    Tendulkar took up cricket at the age of eleven, made his Test match debut on 15 November 1989 against Pakistan in Karachi at the age of sixteen, and went on to represent Mumbai domestically and India internationally for over 24 years. In 2002, halfway through his career, Wisden ranked him the second-greatest Test batsman of all time, behind Don Bradman, and the second-greatest ODI batsman of all time, behind Viv Richards. The same year, Tendulkar was a part of the team that was one of the joint-winners of the 2002 ICC Champions Trophy. Later in his career, Tendulkar was part of the Indian team that won the 2011 Cricket World Cup, his first win in six World Cup appearances for India. He had previously been named "Player of the Tournament" at the 2003 World Cup.
    """

    summary_template = """
    Given the information {information} about a person, I want you to create:
    1. A short summary
    2. Two interesting facts about them
    """
    summary_prompt = PromptTemplate(
        template=summary_template,
        input_variables=["information"]
    )

    # llm = ChatOpenAI(temperature=0, model="gpt-5")
    # llm = ChatAnthropic(temperature=0, model="claude-sonnet-4-6")
    # llm = ChatOpenAI(temperature=0, model="gpt-4o-mini") 
    llm = ChatOllama(temperature=0, model="gemma3:270m")

   
    chain = summary_prompt | llm
    response = chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
