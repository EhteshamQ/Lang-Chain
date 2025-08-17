from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent
from datetime import datetime
from langchain_core.tools import tool

load_dotenv()

query = "What is the current time in London? We are in india"

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

prompt = ChatPromptTemplate.from_template("{input}")
# Ask for the current time

# Chat model limitation

chain = prompt | llm | StrOutputParser()

response = chain.invoke({"input": query})
print(f"Response: {response}")

# Response: I do not have access to real-time information, including the current time. To find out the current time, please check your device's clock, search "current time" on the internet, or ask another device with internet access.

# it is unable to access real-time information, including the current time.


@tool
def get_current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Get the current time in the specified format."""
    current_time = datetime.now()
    return current_time.strftime(format)


prompt_template = hub.pull("hwchase17/react")

tools = [get_current_time]

agent = create_react_agent(llm=llm, tools=tools, prompt=prompt_template)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

response = agent_executor.invoke({"input": query})
