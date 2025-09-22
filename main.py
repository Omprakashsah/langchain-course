from dotenv import load_dotenv #Loads environment variables from a .env file into your system environment.
from langchain_openai import ChatOpenAI

load_dotenv()

from langchain import hub #hub is LangChain’s model/prompt repository.
from langchain.agents import AgentExecutor #The AgentExecutor runs an Agent.
from langchain.agents.react.agent import create_react_agent #Creates an ReAct Agent.
from langchain_tavily import TavilySearch #Provides a search tool powered by Tavily an AI-first search engine.

tools = [TavilySearch()]
llm = ChatOpenAI(model='gpt-4o-mini')
react_promt = hub.pull('hwchase17/react')
agent= create_react_agent(
    llm = llm,
    tools=tools,
    prompt=react_promt,
)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
chain = agent_executor

def main():
    query = "search for 3 AI engineer job postings in the Bay Area using LangChain on public job boards and list details"
    result = chain.invoke(input={"input": query})
    print("Agent result:\n", result)


if __name__ == "__main__":
    main()
