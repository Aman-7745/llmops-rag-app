from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig,FiltrationConfig,ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv
from pathlib import Path

# load the api
load_dotenv()

# define path

ROOT_PATH = Path(__file__).parent
# print(ROOT_PATH)



# create the directory

DATASET_DIR = ROOT_PATH/"datasets"
DOCS_PATH = ROOT_PATH / "data" / "processed"

DATASET_DIR.mkdir(exist_ok =True)


def get_docs_path(directory_path: Path | str) -> list[str]:
    directory_path = Path(directory_path)
    if directory_path.exists() and directory_path.is_dir():
        paths = directory_path.glob("*.txt")
    return [path.as_posix() for path in paths]




filtration_config = FiltrationConfig(
synthetic_input_quality_threshold=0.6, # minimum critic score to accept
max_quality_retries=2, # rephrase attempts before keeping the best version↪
critic_model =  "gpt-5.4-mini", # evaluator LLM
)


evolution_config = EvolutionConfig (
num_evolutions=2, # evolution depth
evolutions={                            # probabilities must sum to 1
Evolution.MULTICONTEXT: 0.25,
Evolution.CONCRETIZING: 0.25,
Evolution.CONSTRAINED: 0.25,
Evolution.COMPARATIVE: 0.25,
},
)




context_config = ContextConstructionConfig(
critic_model="gpt-5.4-mini",
max_contexts_per_document=2, # 14 transcripts × 2 = 28 groups
context_quality_threshold=0.6,
max_retries=2,
)

# create synthesizer

synthesizer = Synthesizer(
model="gpt-5.4-mini",
filtration_config=filtration_config,
evolution_config=evolution_config,
)


# generate the goldens

    # generate the goldens
goldens = synthesizer.generate_goldens_from_docs(
    document_paths=get_docs_path(DOCS_PATH),
    max_goldens_per_context=3,
    context_construction_config=context_config)


# Saving the goldens data set

GOLDENS_DIR = DATASET_DIR/"golden"
GOLDENS_DIR.mkdir(exist_ok = True, parents = True)


    # save the goldens
synthesizer.save_as(
    file_type="json",
    directory=GOLDENS_DIR.as_posix(),
    file_name="golden_dataset"
    )
    
