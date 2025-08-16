from dotenv import load_dotenv
import os

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

todoist_api_key = os.getenv("TODOIST_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

# this is the LLM initialization
llm = ChatGoogleGenerativeAI(model= 'gemini-2.5-flash',
                            api_key = gemini_api_key,
                            temperature= 0.3
                            )

# create a user prompt to chat with LLM
system_prompt = ("LLM will get the system prompt merged with the user prompt ad"
                 "ding more general context for the LLM")
user_input = "no your wrong"

prompt = ChatPromptTemplate([("system", system_prompt),("user", user_input)])

chain = prompt | llm | StrOutputParser()

response = chain.invoke({"input":user_input})
print(response)






