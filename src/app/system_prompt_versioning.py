from langfuse import get_client
from dotenv import load_dotenv


load_dotenv()
chunk_size = 300
chunk_overlap = 30
output_dimensions = 1024
k = 3


system_prompt = """You are a helpful assistant. Answer the user query
based on the given context only. If you do not know the answer
say I don't know. Do not add any preamble to the response.
Always try to answer in simple language. make sure your answer sticks to the input and the available context,
and be factually correct"""

langfuse = get_client()

langfuse = get_client()

with langfuse.start_as_current_observation(
    as_type="chain",
    name="system-prompt-versioning",
    input={"prompt_name": "rag_app_system_prompt", "labels": ["baseline"]},
) as observation:
    created_prompt = langfuse.create_prompt(
        name="rag_app_system_prompt",
        type="text",
        prompt=system_prompt,
        labels=["baseline"],
        config={
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "output_dims": output_dimensions,
            "k": k
        }
    )
    observation.update(
        output={"prompt_name": "rag_app_system_prompt", "version": created_prompt.version, "labels": created_prompt.labels}
    )

langfuse.flush()

print(created_prompt.prompt)
print(created_prompt.version)
print(created_prompt.labels)
