import os

from dotenv import load_dotenv


def main():
    print("Hello from langchain-course!")
    load_dotenv()
    # print(os.getenv("OPENAI_API_KEY"))
    # print(os.getenv("ANTHROPIC_API_KEY"))


if __name__ == "__main__":
    main()
