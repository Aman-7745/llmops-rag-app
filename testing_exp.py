from config.parameter_config import params_config
import pprint
import langfuse
from langfuse import get_client
from dotenv import load_dotenv
load_dotenv()

# pprint.pprint(params_config.model_dump())

# def flatten_params(params_dict: dict) -> dict:
#     config_dict = {}
    
#     for key, value in params_dict.items():
#         if isinstance(value, dict):
#             config_dict.update(flatten_params(value))
#         else:
#             if key in config_dict:
#                 raise ValueError(f"Duplicate key found: {key}")
#             config_dict[key] = value
    
#     return config_dict


def import_system_prompt(label="staging") -> str:
    langfuse = get_client()
    prompt = langfuse.get_prompt(
        name="rag_app_system_prompt",
        type="text",
        label=label
    )
    
    return prompt.prompt

prompt = import_system_prompt(params_config.rag_app.prompt_label)
print(prompt)