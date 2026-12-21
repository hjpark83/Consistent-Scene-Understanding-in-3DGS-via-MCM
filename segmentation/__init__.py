from .edge_utils import CannyEdgeDetector, LoGEdgeDetector
from .feature_field_dataset import FeatureFieldViewData, load_feature_field_directory
from .visualization import save_feature_field_visualizations
from .dino_cache import load_feature_from_cache, save_feature_to_cache

__all__ = [
    "FeatureFieldConfig",
    "FeatureFieldPipeline",
    "SAMMaskGenerator",
    "CannyEdgeDetector",
    "LoGEdgeDetector",
    "FeatureFieldViewData",
    "load_feature_field_directory",
    "save_feature_field_visualizations",
    "load_feature_from_cache",
    "save_feature_to_cache",
]


def __getattr__(name):
    if name in {"FeatureFieldConfig", "FeatureFieldPipeline"}:
        from .feature_field_pipeline import FeatureFieldConfig, FeatureFieldPipeline

        return {"FeatureFieldConfig": FeatureFieldConfig, "FeatureFieldPipeline": FeatureFieldPipeline}[name]
    if name == "SAMMaskGenerator":
        from .sam_refiner import SAMMaskGenerator

        return SAMMaskGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
