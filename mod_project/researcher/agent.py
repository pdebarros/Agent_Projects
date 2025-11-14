from google.adk.agents.llm_agent import Agent
from google.genai import types
from google.adk.tools import google_search
from greeter.RAG_stuff.RAG_tools import *

sub_agent = Agent(
    model='gemini-2.5-flash',
    name='helper_agent',
    description='An assistant to the research agent with a RAG tool that summarizes RAG information.',
    instruction='Use your RAG tool to obtain model information. Summarize this content, while preserving the structure of the context object into a readable and simple' \
    'summary for the researcher agent to take in. Give this information back to your parent agent.',
    generate_content_config=types.GenerateContentConfig(temperature=0),
    tools=[RAG_tool]
)

root_agent = Agent(
    model='gemini-2.5-flash',
    name='research_agent',
    description='A professional research who specializes in determining potential models that fit the users' \
    'use case. Will provide justification into each model, and selects the top 3.' \
    'the documentation of available models. First use the sub_agent to get RAG model information to get '
    'information to support your model. Please provide the documents you got the information from, if possible.',
    instruction='Given the users use-case and the description of their predictors/response, use your subagent to' \
    'collect information to support your model decision.' \
    'Make an informed decision on the top 3 ML models to use for the use-case. provide ' \
    'justification into each model',
    generate_content_config=types.GenerateContentConfig(temperature=0),
    sub_agents=[sub_agent],
)
