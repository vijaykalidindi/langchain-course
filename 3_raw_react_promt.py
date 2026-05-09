
from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# ------ tools ------
    
    # The valid values for product are laptop, headphones and keyboard.
@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog"""
    print(f"   >> Executing tool: get_product_price({product})")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0.0)

    # The valid discount_tier values are bronze, silver and gold.
@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount to the price of a product and return the final price.
    Available tiers bronze, silver and gold.
    """
    print(f"   >> Executing tool: apply_discount({price}, {discount_tier})")
    discount_percentages = {"bronze": 5.0, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0.0)
    return round(price * (1 - discount / 100), 2)


tools = {
    "get_product_price" : get_product_price,
    "apply_discount" : apply_discount,
}

def get_tool_descriptions(tools_dict) :
    descriptions = []

# ------ agent -----

@traceable(name="Langchain traceable loop")
def run_agent(question: str) :
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    # tools_dict = {
    #     "get_product_price" : get_product_price,
    #     "apply_discount" : apply_discount,
    # } 
    

    llm = init_chat_model(model=f"ollama:{MODEL}", temperature=0.0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("="*60)

        # You have two tools available to you: 
        # - get_product_price: to look up the price of a product in the catalog
        # - apply_discount: to apply a discount to the price of a product
        # STRICT RULES - You must always follow these exact rules:
        # 1. NEVER guess or assume the price of any product. 
        # 2. Always get the exact price using only get_product_price
        # 3. Apply discount only after you receive the price and pass the exact price to apply_discount. Do not pass a made up number
        # 4. Never calculate discount using math. Always use apply_discount tool.
        # 5. The valid discount tiers are strings and mentioned in apply_discount, any other discount tier is invalid. Do NOT use a made up number.
        # 6. If the user does not specify a discount tier, ask them which tier to use from the valid discount tiers mentioned in apply_discount. Do NOT assume the discount tier.
        # 7. If the user does not mention a valid discount tier, ask them which tier to use from the valid discount tiers mentioned in apply_discount. Do NOT assume the discount tier.

    messages = [
        SystemMessage(content="""
        You are a helpful shopping assistant. 
        You have access to a product catalog tool and a discount tool.
        STRICT RULES - you must follow these exactly:
        1. NEVER guess or assume any product price. You must call get_product_price first to get the real price.
        2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price - do NOT pass a made-up number.
        3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
        4. If the user does not specify a discount tier, ask them which tier to use - do NOT assume one.
       """),
        HumanMessage(content=question),
    ]

    for iteration in range (1, MAX_ITERATIONS + 1) :
        print(f"\n----- Iteration {iteration} ------")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls
        if not tool_calls:
            print(f"Final answer: {ai_message.content}")
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"   [Tool selected] {tool_name} with args: {tool_args}")
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")


        observation = tool_to_use.invoke(tool_args)
        print(f" [Tool Result] {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

    print("ERROR: Max iterations reached without a final answer.")
    return None

    # response = llm_with_tools.invoke(messages)
    # print(response)

    

def main():
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying gold discount?")
    print(result)


if __name__ == "__main__":
    main()
