"""VisDrone label definitions, taken from the official toolkits."""

# Raw category ids as they appear in DET and MOT annotation files.
CATEGORY_NAMES = {
    0: "ignored-region",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}

# The detector learns the ten object classes; label 0 is background in torchvision,
# so raw ids 1..10 are used directly as training labels.
DETECTION_CLASSES = tuple(range(1, 11))
NUM_DETECTOR_OUTPUTS = len(DETECTION_CLASSES) + 1

# Categories whose boxes mark areas that must not count for or against a model.
IGNORE_CATEGORIES = (0, 11)

# Classes scored by the official MOT toolkit (VisDrone2018-MOT-toolkit/evalMOT.m).
MOT_EVAL_CLASSES = (1, 4, 5, 6, 9)

# Fraction of a box that must lie inside ignored regions for it to be dropped.
IGNORE_OVERLAP_THRESHOLD = 0.5
