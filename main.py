from operator import itemgetter
import os 
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("Initializing components...")

embeddings = OpenAIEmbeddings()


vectorstore = PineconeVectorStore(index_name=os.environ["INDEX_NAME"], embedding=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

    {context}

    Question: {question}

    Provide a detailed answer:
    """
)

def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# ==============================================
# Option 1: Use implementation without LCEL
# ==============================================
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retreive relevant documents
    docs = retriever.invoke(query)

    # Step 2: Format documents into context string
    context = format_docs(docs)

    # Step 3: Format the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Invoke LLM with formatted messages
    response = llm.invoke(messages)

    # Step 5: Return the response content
    return response.content

# ==============================================
# Option 2: Use implementation with LCEL
# ==============================================
def create_retreival_chain_with_lcel():
    """
    Create a retrieval chain using LCEL
    Returns a chain that can e invoked with {"question": "..."}
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain


if __name__ == "__main__":
    print("Retrieving...")

    #Query
    query = "What is pinecone in machine learning?"
    #llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    llm = ChatOpenAI()

    # ==============================================
    # Option 0: Raw invocation without RAG
    # ==============================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM invocation (no RAG)")
    print("=" * 70 + "\n")
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    # ==============================================
    # Option 1: Use implementation without LCEL
    # ==============================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCEL")
    print("=" * 70 + "\n")
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)


    # ==============================================
    # Option 2: Use implementation with LCEL (Better Approach)
    # ==============================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: With LCEL")
    print("=" * 70 + "\n")
    print("Why LCEL is better: ")
    print("- More concise and declarative")
    print("- Builtin streaming: chain.stream()")
    print("- Builtin async: chain.invoke()")
    print("- Easy to compose with other chains")
    print("- Better for production use")
    print("=" * 70 + "\n")

    chain_with_lcel = create_retreival_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question":query})
    print("\nAnswer:")
    print(result_with_lcel)



