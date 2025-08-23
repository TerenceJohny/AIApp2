import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
#from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from todoist_api_python.api import TodoistAPI

load_dotenv()
todoist_api_key = os.getenv("TODOIST_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

@tool
def add_task(task, desc=None):
    """ Add new tasks. Use this when user wants to add or create tasks. Figure out a meaningful description based on
    on the input. and pass the description as the 'desc' argument """
    todoist = TodoistAPI(todoist_api_key)
    todoist.add_task(content=task,
                     description=desc
                     )
    return f'Task "{task}" added with description "{desc or ""}".'

@tool
def show_tasks():
    """show all the tasks"""
    return
@tool
def mark_tasks():
    """Mark a task completed"""
    return "if your seeing this your selected task has been marked complete. Thanks"

@tool
def delete_tasks():
    """Delete all the tasks and clear the slate"""
    return " the todoist list has been deleted and slate has been cleaned."

tools = [add_task, show_tasks, mark_tasks, delete_tasks]


# this is the LLM initialization
llm = ChatGoogleGenerativeAI(model= 'gemini-2.5-flash',
                            api_key = gemini_api_key,
                            temperature= 0.3
                            )

# create a user prompt to chat with LLM
system_prompt = ("You are an AI assistant. You can manage tasks using the available tools, "
    "but you can also answer general questions if no tool is needed. You will also show all tasks added if asked for ")

prompt = ChatPromptTemplate([("system", system_prompt), MessagesPlaceholder("history"),
                             ("user", "{input}"),
                             MessagesPlaceholder("agent_scratchpad")
                             ])

history = []
#chain = prompt | llm | StrOutputParser()
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

#response = chain.invoke({"input":user_input})


while True:
    user_input = input("You: ")
    response = agent_executor.invoke({"input": user_input, "history": history})
    print(response['output'])
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response['output']))





