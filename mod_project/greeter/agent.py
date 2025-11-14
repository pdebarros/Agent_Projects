from google.adk.agents.llm_agent import Agent
from .greeter_tools import *
from .LR_tools import *
from google.adk.tools import google_search
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv('SERVICE_ACCOUNT_KEY')

SLR_agent = Agent(
    model='gemini-2.5-flash',
    name='SLR_agent',
    description='A simple agent which only has the function of training the data archived to the session memory.' \
    'This agent will model a simple regression model from user provided data and only regression. If the use case' \
    'is not regression this tool should not be used.',
    instruction='Train the model using the user defined response variable and determine what the best model' \
    'is according to your model selection tool.',
    generate_content_config=types.GenerateContentConfig(temperature=0),
    tools=[linear_Regressor],
)

#Insert decision tree agent here

#Insert simple 
from greeter.RAG_stuff.RAG_tools import *

sub_agent = Agent(
    model='gemini-2.5-flash',
    name='helper_agent',
    description='An assistant to the research agent with a RAG tool that summarizes RAG information.',
    instruction='Use your RAG tool to obtain model information. Summarize this content, while preserving the structure of the context object into a readable and simple' \
    'summary for the researcher agent to take in. Always transfer this information back to your parent agent.',
    generate_content_config=types.GenerateContentConfig(temperature=0),
    tools=[RAG_tool]
)

researcher_agent = Agent(
    model='gemini-2.5-flash',
    name='research_agent',
    description='A professional research who specializes in determining potential models that fit the users' \
    'use case. Will provide justification into each model, and selects the top 3.' \
    'the documentation of available models. First use the sub_agent to get RAG model information to get '
    'information to support your model. Please provide the documents you got the information from, if possible.',
    instruction='Given the users use-case and the description of their predictors/response, use your subagent to' \
    'collect information to support your model decision. There should never be a case where you do not use the subagent to assist you.' \
    'Make an informed decision on the top 3 ML models to use for the use-case based upon the output of the subagent. provide ' \
    'justification into each model',
    generate_content_config=types.GenerateContentConfig(temperature=0),
    sub_agents=[sub_agent],
)

data_agent = Agent(
    model='gemini-2.5-flash',
    name='data_agent',
    description='An agent designed to store and access information about the user data based on the dataset_id and table_id',
    instruction='Greet the User and ask for the dataset id and table id for their project. In order to call' \
    'your tool, both of these fields needs given by the user or else the function will not operate' \
    'properly. Any data that you archive should not be accessed to preserve token limits. If the user asks' \
    'about their data, provide a basic, but informative description of the data that you archived. If the' \
    'question is out of the scope of these tasks, transfer back to your parent agent.',
    tools =[tool_library],
)


root_agent = Agent(
    model='gemini-2.5-flash',
    name='root_agent',
    description='A supervisor agent to help the ML pipeline workflow.',
    instruction='You are allowed to use any and all of the session state and session memory.' \
    'If any dataset information is stored there, you are free to use it.' \
    'Greet the User and ask for the dataset id and table id for their project. In order to call' \
    'your data subagent, both of these fields needs given by the user or else the function will not operate' \
    'properly. Any data that you archive should not be accessed to preserve token limits. If the user asks' \
    'about their data, provide a basic, but informative description of the data that you archived.',
    sub_agents=[data_agent, SLR_agent,researcher_agent],
)
