from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from utils.prompt import SYSTEM_PROMPT_TEMPLATE, INITIAL_PROMPT_TEMPLATE
from utils.llm_tools import retrieve_data


def create_model(gemini_key, model_name='gemini-2.5-flash', temperature=0.2):
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        api_key=gemini_key
    )
    return llm.bind_tools([retrieve_data])

def get_response(llm, faiss_store, query, history=None):
    # First, determine if we should call the retrieval function
    '''
    history = [
    {
        "role": "user",
        "content": "What is the capital of France?"
    },
    {
        "role": "assistant",
        "content": "The capital of France is Paris."
    }
    ]
    '''
    # Format history for prompt and taking the last 3 convo
    print("Original History:\n", history)
    if history is None:
        history = []
    formatted_history = ""
    for msg in history[-6:]: # last 6 messages
        formatted_history += f"{msg['role'].capitalize()}: {msg['content']}\n"

    print("Formatted History:\n", formatted_history)

    initial_prompt = INITIAL_PROMPT_TEMPLATE.format(query=query, history=formatted_history)
    decision_response = llm.invoke(initial_prompt)

    print("Got Initial Decision, Response:\n", decision_response)

    if decision_response.tool_calls:
        if decision_response.tool_calls[0]["name"] == "retrieve_data":
            retrieval_result = retrieve_data.run({
                "faiss_store": faiss_store,
                "query": query
            })
            system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=retrieval_result, question=query, history=formatted_history)
            final_response = llm.invoke(system_prompt)
            return final_response.content
        
    print("No Tool Call Made")
    
    return decision_response.content