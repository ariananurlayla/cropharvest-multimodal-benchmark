"""Central configuration for the multimodal crop-classification benchmark.

The released pipeline supports the public CropHarvest benchmark only.  It
contains no local field data, crop-phase labels, or private study notes.

Channels (18 total, 12 monthly values each):
  Sentinel-1 VV/VH; Sentinel-2 B2--B12; ERA5 temperature/precipitation;
  SRTM elevation/slope; and NDVI.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

MONTHS: List[str] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

CLASS_NAMES: List[str] = ["Rice", "Corn", "Sugarcane", "Other"]
NUM_CLASSES: int = len(CLASS_NAMES)

TARGET_CLASS: str = "crop_class"

# --- NASA CropHarvest (Tseng et al., NeurIPS D&B 2021; Zenodo 10251170) ---
CROPHARVEST_ZENODO_ID: str = "10251170"
CROPHARVEST_FILES: Dict[str, str] = {
    "features": "features.tar.gz",
    "labels": "labels.geojson",
}
CROPHARVEST_DEFAULT_ROOT: str = "data/cropharvest"

CROPHARVEST_CHANNELS: List[str] = [
    "VV", "VH",
    "B2", "B3", "B4", "B5", "B6", "B7", "B8",
    "B8A", "B9", "B11", "B12",
    "temperature_2m", "total_precipitation",
    "elevation", "slope",
    "NDVI",
]

CROPHARVEST_LABEL_MAP: Dict[str, int] = {
    "rice": 0, "paddy rice": 0,
    "maize": 1, "corn": 1, "maïs": 1, "mais": 1,
    "sugarcane": 2, "canne à sucre": 2, "canne a sucre": 2,
}

CROPHARVEST_REFERENCE: str = (
    "G. Tseng, I. Zvonkov, C. L. Nakalembe, H. Kerner, "
    "CropHarvest: A global dataset for crop-type classification, "
    "NeurIPS Datasets and Benchmarks, 2021."
)
CROPHARVEST_LICENSE: str = "CC-BY-SA-4.0"

CROPHARVEST_REGIONS: Dict[str, Dict[str, float]] = {
    "sea": {"lat_min": -11.0, "lat_max": 28.5,
            "lon_min": 92.0, "lon_max": 141.5},
}


@dataclass
class TrainingConfig:
    data_path: str = "data.csv"
    output_dir: str = "outputs"
    seed: int = 42
    train_size: float = 0.8
    val_size: float = 0.1
    test_size: float = 0.1
    conv_channels: Optional[List[int]] = None
    kernel_size: int = 5
    dropout: float = 0.2
    fc_hidden: int = 128
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 150
    early_stop_patience: int = 20
    lr_patience: int = 10
    lr_factor: float = 0.5
    loss: str = "focal"
    focal_gamma: float = 2.0
    baseline: str = "lightgbm"
    cloud_interp: str = "median"
    modalities: Optional[str] = None
    select_features: Optional[str] = None
    min_class_coverage: int = 5
    num_workers: int = 0
    device: Optional[str] = None

    def __post_init__(self):
        if self.conv_channels is None:
            self.conv_channels = [64, 128, 256]

    def to_dict(self) -> dict:
        return asdict(self)
