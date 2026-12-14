from dataclasses import dataclass


@dataclass
class TrainState:
    """Track number of steps, examples, and tokens processed"""

    step: int = 0  # Total number of batches processed
    accum_step: int = 0  # Number of gradient accumulation steps
    samples: int = 0  # total # of examples used
    tokens: int = 0  # total # of tokens processed
