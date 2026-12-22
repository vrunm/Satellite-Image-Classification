"""Major world places from Natural Earth (public domain, naturalearthdata.com)."""
import requests

BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
FILES = [
    "ne_50m_geography_regions_polys",
    "ne_50m_geography_regions_points",
    "ne_50m_geography_regions_elevation_points",
    "ne_50m_geography_marine_polys",
    "ne_50m_lakes",
    "ne_50m_rivers_lake_centerlines",
    "ne_50m_populated_places_simple",
]


def category(file, kind):
    """Group Natural Earth's feature classes into the names shown in the app."""
    kind = kind.lower()
    if "populated_places" in file:
        return "Cities"
    if "lake centerline" in kind:  # the line of a river where it crosses a lake
        return "Rivers"
    if "lake" in kind or "reservoir" in kind:
        return "Lakes"
    if "river" in kind:
        return "Rivers"
    if "marine" in file:
        return "Oceans, seas and bays"
    for word, name in (("desert", "Deserts"), ("range", "Mountains"), ("mountain", "Mountains"),
                       ("island", "Islands"), ("peninsula", "Peninsulas"), ("plateau", "Plateaus"),
                       ("plain", "Plains and lowlands"), ("lowland", "Plains and lowlands"),
                       ("basin", "Basins"), ("delta", "Deltas"), ("wetland", "Wetlands"),
                       ("waterfall", "Waterfalls"), ("cape", "Capes"), ("valley", "Valleys"),
                       ("tundra", "Tundra")):
        if word in kind:
            return name
    return None


def group(collections):
    """{file name: GeoJSON} -> {category: {place name: [geometry, ...]}}."""
    places = {}
    for file, collection in collections.items():
        for feature in collection["features"]:
            # Property names are upper case in some files and lower case in others.
            props = {key.lower(): value for key, value in feature["properties"].items()}
            name, geometry = props.get("name"), feature.get("geometry")
            kind = category(file, props.get("featurecla") or "")
            if not (name and geometry and kind):
                continue
            if name.isupper():
                name = name.title()
            places.setdefault(kind, {}).setdefault(name, []).append(geometry)
    return {kind: dict(sorted(names.items())) for kind, names in sorted(places.items())}


def load():
    collections = {}
    for file in FILES:
        response = requests.get(f"{BASE}{file}.geojson", timeout=60)
        response.raise_for_status()
        collections[file] = response.json()
    return group(collections)


def bounds(geometries):
    """(south, west, north, east) of a list of GeoJSON geometries."""
    lons, lats = [], []

    def walk(coordinates):
        if isinstance(coordinates[0], (int, float)):
            lons.append(coordinates[0])
            lats.append(coordinates[1])
        else:
            for part in coordinates:
                walk(part)

    for geometry in geometries:
        walk(geometry["coordinates"])
    return min(lats), min(lons), max(lats), max(lons)
