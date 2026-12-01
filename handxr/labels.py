"""Patient attributes the models are conditioned on, and their integer codes."""
import torch

CATEGORIES = {
    "sex": {"male": 0, "female": 1},
    "race": {"white": 0, "hispanic": 1, "unknown": 2, "black": 3, "asian": 4},
    "cohort": {"control": 0, "rheum": 1, "oai": 2},
    "pain": {"negative": 0, "positive": 1},
    "arthritis": {"none": 0, "rheum": 1, "osteo": 2},
}

# readable descriptions, used in --help and the README
DESCRIPTIONS = {
    "sex": "male | female",
    "race": "white | hispanic (Hispanic or Latino) | unknown (no matching concept) | black (Black or African American) | asian",
    "cohort": "control (in-house control cohort) | rheum (in-house rheumatology cohort) | oai (Osteoarthritis Initiative)",
    "pain": "negative | positive",
    "arthritis": "none | rheum | osteo",
}


def make_labels(batch_size, device, sex, race, cohort, pain, arthritis, age):
    """Label dict in the format the models expect, with the same values repeated for the whole batch."""
    def code(name, value):
        table = CATEGORIES[name]
        if value not in table:
            raise ValueError(f"{name} must be one of {list(table)}, got {value!r}")
        return torch.full((batch_size,), table[value], dtype=torch.int32, device=device)

    return {
        "sex": code("sex", sex),
        "race": code("race", race),
        "cohort": code("cohort", cohort),
        "pain": code("pain", pain),
        "arth": code("arthritis", arthritis),
        # years; float64 (NumPy's default float type)
        "age": torch.full((batch_size,), float(age), dtype=torch.float64, device=device),
    }
