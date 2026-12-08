"""Shared dataset and protocol constants for MVTec AD."""

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

TEXTURE_CATEGORIES: tuple[str, ...] = (
    "carpet",
    "grid",
    "leather",
    "tile",
    "wood",
)

OBJECT_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "hazelnut",
    "metal_nut",
    "pill",
    "screw",
    "toothbrush",
    "transistor",
    "zipper",
)

GRAYSCALE_CATEGORIES: tuple[str, ...] = (
    "grid",
    "screw",
    "zipper",
)

PRIOR_SUBSET_5: tuple[str, ...] = (
    "carpet",
    "grid",
    "screw",
    "transistor",
    "cable",
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
