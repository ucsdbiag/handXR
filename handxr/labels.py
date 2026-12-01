"""Patient attributes the models are conditioned on, and the bone label map."""
import torch

# Bone label map: 0 = background, k = BONES[k - 1]. Mask channel c holds bone c + 1.
BONES = [
    "capitate",
    "distal phalanx 1", "distal phalanx 2", "distal phalanx 3", "distal phalanx 4", "distal phalanx 5",
    "hamate",
    "lunate",
    "metacarpal 1", "metacarpal 2", "metacarpal 3", "metacarpal 4", "metacarpal 5",
    "middle phalanx 2", "middle phalanx 3", "middle phalanx 4", "middle phalanx 5",
    "pisiform",
    "proximal phalanx 1", "proximal phalanx 2", "proximal phalanx 3", "proximal phalanx 4", "proximal phalanx 5",
    "scaphoid",
    "trapezium",
    "trapezoid",
    "triquetrum",
]
assert len(BONES) == 27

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


def make_labels(batch_size, device, sex=None, race=None, cohort=None, pain=None, arthritis=None, age=None):
    """Label dict in the format the models expect.

    Each attribute is either one value for the whole batch or a list with one value per image.
    None means "not given": the model generates without that attribute. With every attribute
    None the condition is the same as the model's unconditional one.
    """
    def per_image(name, value):
        if isinstance(value, (list, tuple)):
            if len(value) != batch_size:
                raise ValueError(f"{name}: got {len(value)} values for a batch of {batch_size}")
            return list(value)
        return [value] * batch_size

    def code(name, value):
        table = CATEGORIES[name]
        codes = []
        for v in per_image(name, value):
            if v is None:
                codes.append(len(table))  # the extra "not given" class
            elif v in table:
                codes.append(table[v])
            else:
                raise ValueError(f"{name} must be one of {list(table)} or None, got {v!r}")
        return torch.tensor(codes, dtype=torch.int32, device=device)

    ages = [float("nan") if a is None else float(a) for a in per_image("age", age)]  # NaN = not given
    return {
        "sex": code("sex", sex),
        "race": code("race", race),
        "cohort": code("cohort", cohort),
        "pain": code("pain", pain),
        "arth": code("arthritis", arthritis),
        # years; float64 (NumPy's default float type)
        "age": torch.tensor(ages, dtype=torch.float64, device=device),
    }
