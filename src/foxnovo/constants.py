"""Shared scientific and vocabulary constants for FoxNovo."""

PROTON_MASS = 1.007276466879
HYDROGEN_MASS = 1.007825035
OXYGEN_MASS = 15.99491463
WATER_MASS = 18.01056
ISOTOPE_MASS_DIFF = 1.0033548378
STOP_TOKEN = "$"


def normalize_fragmentation_type(value: str) -> str:
    """Accept the EXD spelling used by earlier checkpoints and configurations."""
    mode = str(value).strip().upper()
    if mode == "HCD":
        return "HCD"
    if mode in ("ETHCD", "EXD"):
        return "EThcD"
    raise ValueError(f"Expected HCD or EThcD, got {value!r}")
