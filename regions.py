"""The regions outside the US, shared by the fire models and the ocean maps."""
# name: (south, north, west, east)
BOXES = {
    "India": (6, 36, 68, 98),
    "Europe": (34, 72, -25, 45),
    "Africa": (-35, 38, -19, 52),
    "South America": (-56, 13, -82, -34),
}

# The fire models cover the rest of the land in more, smaller boxes.
FIRE_BOXES = {
    **BOXES,
    "Canada and Alaska": (41, 72, -170, -52),
    "Mexico and Central America": (7, 33, -118, -59),
    "Australia and Oceania": (-48, 0, 112, 180),
    "Russia": (41, 78, 27, 180),
    "Rest of Asia": (-11, 56, 26, 146),
}
