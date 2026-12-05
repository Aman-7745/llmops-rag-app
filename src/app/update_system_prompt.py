from langfuse import get_client
from dotenv import load_dotenv


load_dotenv()
langfuse = get_client()

# to provide the best version to application

langfuse.update_prompt(
    name = "rag_app_system_prompt",
    version = None,
    new_labels=["staging"]
    
)