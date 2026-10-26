"""Dataset-wide constants (see dev/01_dataset.md)."""

NUM_CLASSES = 16
H, W = 600, 800
NUM_TRAIN = 4000
TEST_IDS = range(4000, 5000)

# Class names assigned by visual inspection; Kaggle provides IDs only.
CLASS_NAMES = [
    "sky/bg", "tree-A", "road", "ground-misc", "house-A", "tree-B", "hedge", "conifer",
    "driveway", "house-B", "house-C", "tree-C", "fence", "car", "tree-D", "roof-D",
]

# Training images are ordered by weather in blocks of 1000 file names.
WEATHER_BLOCKS = {
    "Normal": (0, 1000),
    "Rain": (1000, 2000),
    "Snow": (2000, 3000),
    "Fallen": (3000, 4000),
}


def weather_of(index: int) -> str:
    for name, (a, b) in WEATHER_BLOCKS.items():
        if a <= index < b:
            return name
    raise ValueError(f"index {index} is not a training image")
