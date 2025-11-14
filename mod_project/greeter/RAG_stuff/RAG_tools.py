from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
import vertexai
import os
from dotenv import load_dotenv
from google.adk.tools import ToolContext
load_dotenv()

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv('SERVICE_ACCOUNT_KEY')
PROJECT_ID = os.getenv('PROJECT_ID')
#location = os.getenv('GOOGLE_CLOUD_LOCATION')


# rag_corpus = rag.get_corpus("projects/903617227133/locations/us-south1/ragCorpora/7054888816275881984")

def import_to_RAG():
    gcp_path = os.getenv("GCP_PATH")
    gcp_uri = os.getenv("GCP_URI")
    try:
        rag.import_files(
        corpus_name=gcp_path,
        paths=[gcp_uri],
        transformation_config=rag.TransformationConfig(
            chunking_config=rag.ChunkingConfig(
                chunk_size=512,
                chunk_overlap=100,
            ),
        ),
        max_embedding_requests_per_min=1000,
    )
        return "Document stored to RAG Engine..."
    except Exception as e:
        return f"Document failed to be stored, exception:{e}"
    
def RAG_tool(text:str, tool_context:ToolContext):
    '''
    Queries the RAG database. This database contains useful information regarding the usecases and
    implementations of a variety of different machine learning models. Your priority is looking for the top
    models that fit the user's use case. You may call this tool a maximum of 2 times to refine your
    intution of the best fitting models to the use case. Ensure that you do not exceed this threshold.

    input:
    text (str): The query that you want to pass to the vector database.

    output (str): The result of the query.
    '''
    vertexai.init(project=PROJECT_ID, location='us-south1')
    rag_corpus = rag.get_corpus(os.getenv('GCP_PATH'))
    rag_retrieval_config = rag.RagRetrievalConfig(
    top_k=3,  # Optional
    filter=rag.Filter(vector_distance_threshold=0.5),  # Optional
    )
    response = rag.retrieval_query(
    rag_resources=[
        rag.RagResource(
            rag_corpus=rag_corpus.name,
            # Optional: supply IDs from `rag.list_files()`.
            # rag_file_ids=["rag-file-1", "rag-file-2", ...],
        )
    ],
    text=text,
    rag_retrieval_config=rag_retrieval_config,
)
    print(response.contexts)
    #tool_context.state['models'] = rag_text
    return str(response.contexts)

    
    

    
