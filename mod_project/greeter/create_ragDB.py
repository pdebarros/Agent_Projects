from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
import vertexai
import os
from dotenv import load_dotenv
load_dotenv()

# do not run, RAG Engine Corpus has already been created and is ready for documents


os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv('SERVICE_ACCOUNT_KEY')
PROJECT_ID = os.getenv('PROJECT_ID')
#location = os.getenv('GOOGLE_CLOUD_LOCATION')
os.environ.pop("GOOGLE_CLOUD_LOCATION",None)

vertexai.init(project=PROJECT_ID, location='us-south1')

embedding_model_config = rag.RagEmbeddingModelConfig(
    vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
        publisher_model="publishers/google/models/text-embedding-005"
    )
)

rag_corpus = rag.create_corpus(
    display_name = "Model_corpus",
    backend_config=rag.RagVectorDbConfig(
        rag_embedding_model_config=embedding_model_config
    ),
)
rag.get_corpus(rag_corpus.name)




