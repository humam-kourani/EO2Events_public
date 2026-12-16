"""Definitions used by the MODIS MCD12Q1 case-study adapter.

The core compiler is source-agnostic.  These constants are deliberately kept in
an adapter module so that another categorical Earth-observation product can
supply its own codebook and quality vocabulary.
"""

from __future__ import annotations

LAND_COVER: dict[int, str] = {
    1: "Evergreen Needleleaf Forest",
    2: "Evergreen Broadleaf Forest",
    3: "Deciduous Needleleaf Forest",
    4: "Deciduous Broadleaf Forest",
    5: "Mixed Forest",
    6: "Closed Shrublands",
    7: "Open Shrublands",
    8: "Woody Savannas",
    9: "Savannas",
    10: "Grasslands",
    11: "Permanent Wetlands",
    12: "Croplands",
    13: "Urban and Built-up Lands",
    14: "Cropland/Natural Vegetation Mosaics",
    15: "Permanent Snow and Ice",
    16: "Barren",
    17: "Water Bodies",
}

# The MCD12Q1 v6.1 QC code meanings are taken from the official user guide.
QC_DESCRIPTIONS: dict[int, str] = {
    0: "classified land",
    1: "unclassified land",
    2: "classified water",
    3: "unclassified water",
    4: "classified sea ice",
    5: "misclassified water",
    6: "omitted snow/ice",
    7: "misclassified snow/ice",
    8: "backfilled label",
    9: "forest type changed by climate-based post-processing",
    10: "no data",
    255: "raster fill / NoData",
}

# Table 1 groups. The original source states remain available for each event.
FAMILY_BY_CODE: dict[int, int] = {
    1: 1,
    2: 1,
    3: 1,
    4: 1,
    5: 1,
    6: 2,
    7: 2,
    8: 2,
    9: 2,
    10: 3,
    12: 3,
    14: 3,
    11: 4,
    17: 4,
    13: 5,
    15: 5,
    16: 5,
}
FAMILY_LABELS: dict[int, str] = {
    1: "Forest",
    2: "Open woody",
    3: "Agro-herbaceous",
    4: "Wet / water",
    5: "Artificial / bare / cryo",
}

# MODIS sinusoidal global grid constants from the MCD12Q1 v6.1 user guide.
MODIS_ULX = -20015109.354
MODIS_ULY = 10007554.677
MODIS_RESOLUTION = 463.312716525
MODIS_NODATA = 255
QC_NO_DATA = 10
