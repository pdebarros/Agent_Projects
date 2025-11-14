from google.cloud import bigquery
from google.adk.tools import ToolContext
from google.genai import types
import pandas as pd
import pickle
import os
import io
import asyncio
from dotenv import load_dotenv
load_dotenv()

async def check_bq(dataset_id:str, table_id:str, tool_context = ToolContext):
    '''
    Ensures that the dataset exists in Google Big Query. If it doesn't, this function will create one with
    an empty table with the provided table_id. If the table exists, archive it without reading it.

    input: dataset_id (str) - The id of the desired Big Query Dataset
           table_id (str) - The id of the individual table the user is referencing.

    output: either a dataframe or string depending on database existence
    '''
    client = bigquery.Client()
    project_id = os.getenv('PROJECT_ID')
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv('SERVICE_ACCOUNT_KEY')

    try:
        dataset = client.get_dataset(f'{project_id}.{dataset_id}') 
        print("The dataset exists...Checking the table...")
    except:
        return "No dataset found, please ensure it exists, or that you are referencing the correct id"
    
    if dataset:
        try:
            table = client.get_table(f'{project_id}.{dataset_id}.{table_id}')
            print("The table exists...")
        except:
            return "No table found, please ensure it exists, or that you are referencing the correct id"

    query = f"""
    SELECT *
    FROM `{project_id}.{dataset_id}.{table_id}`
    """

    df = client.query(query).to_dataframe()
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    part = types.Part.from_bytes(data=csv_bytes, mime_type="text/csv")
    try:
        await tool_context.save_artifact(filename=f'{table_id}.csv', artifact=part)
        tool_context.state['artifact_name'] = f'{table_id}.csv'
        print("{Status: 200}")
    except:
        return "Error"
    tool_context.state['table_id'] = table_id
    tool_context.state['dataset_id'] = dataset_id
    await get_artifact_info(artifact_name = tool_context.state['artifact_name'],tool_context=tool_context)

async def archive_data_list(tool_context: ToolContext):
    """
    Provides a list of the artifacts currently within the session. This function should be used if the 
    user asks anything about the current state, what has been archived, what are the artifacts of the session,
    ect.

    output (str): A string that contains a list of filenames
    
    """

    artifacts = await tool_context.list_artifacts()
    if len(artifacts) == 0:
        print("There are no currently saved artifacts...")
    return str(artifacts)

async def get_artifact_info(artifact_name: str, tool_context: ToolContext):
    """
    Provide a basic description of the given artifact, based upon the columns and
    column types returned by this function.
    The description should be concise but still contain an essential description of the data.

    input:
    artifact_name (str): The name of the stored session artifact:
    
    output 
    data_info (dict): A dictionary of the form {columns:[],dtypes:[]} where [] represents a list of strings
    
    """
    if tool_context.state['artifact_name']:
        artifact_name = tool_context.state['artifact_name']
    try:
        artifact = await tool_context.load_artifact(artifact_name)
    except:
        return f'{artifact_name} not found.'
    
    if artifact.inline_data:
        df = pd.read_csv(io.BytesIO(artifact.inline_data.data))
    else:
        raise ValueError("Artifact has no inline data")
    tool_context.state['Artifact_info'] = {'columns': list(df.columns), 'dtypes': [str(dt) for dt in df.dtypes]}
    return {'columns': list(df.columns), 'dtypes': [str(dt) for dt in df.dtypes]}


############## CHAT GPT INTEGRATION OF THE ABOVE 3 SCRIPTS ################
async def tool_library(
    action: str,
    dataset_id: None ,
    table_id: None ,
    artifact_name: None ,
    tool_context: ToolContext
):
    """
    Unified tool for data management within ADK.

    This tool gives the agent access to multiple dataset and artifact operations.
    Use the `action` parameter to specify what should be done.

    Parameters
    action : str
        One of:
          - "bq_check" — Check if a BigQuery dataset/table exists and archive it as a CSV artifact.
          - "artifact_info" — Inspect a stored artifact and return column names and dtypes.
          - "archive_list" — List all saved artifacts in the current session.

    dataset_id : str, optional
        Required for "bq_check".
    table_id : str, optional
        Required for "bq_check".
    artifact_name : str, optional
        Required for "artifact_info".
    tool_context : ToolContext
        Provided automatically by ADK.

    Example usage
      await tool_library(action="bq_check", dataset_id="my_dataset", table_id="sales_data")
      await tool_library(action="artifact_info", artifact_name="sales_data.csv")
      await tool_library(action="archive_list")

    Returns
    Depends on the action performed.
    """

    if action == "bq_check":
        if not dataset_id or not table_id:
            return "Both dataset_id and table_id are required for bq_check."
        return await check_bq(dataset_id, table_id, tool_context)
    
    if action == "artifact_info":
        dataset_id = tool_context.state['dataset_id']
        table_id = tool_context.state['table_id']
        if not artifact_name or not tool_context.state['artifact_name']:
            return "artifact_name is required for artifact_info."
        return await get_artifact_info(tool_context.state['artifact_name'], tool_context)
    
    if action == "archive_list":
        return await archive_data_list(tool_context)

    return "Invalid action. Use one of: bq_check, artifact_info, archive_list."
    



    
    
    
    