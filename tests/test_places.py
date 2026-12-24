from satapp.landcover.places import bounds, group


def feature(name, kind, coordinates=(1, 2)):
    return {"properties": {"NAME": name, "FEATURECLA": kind},
            "geometry": {"type": "Point", "coordinates": list(coordinates)}}


def test_places_are_grouped_by_type():
    grouped = group({"ne_50m_geography_regions_polys": {"features": [
        feature("SAHARA", "Desert"), feature("Alps", "Range/mtn"), feature(None, "Desert")]}})
    assert list(grouped) == ["Deserts", "Mountains"]
    assert list(grouped["Deserts"]) == ["Sahara"]


def test_a_river_crossing_a_lake_stays_one_river():
    grouped = group({"ne_50m_rivers_lake_centerlines": {"features": [
        feature("Nile", "River"), feature("Nile", "Lake Centerline")]}})
    assert len(grouped["Rivers"]["Nile"]) == 2


def test_bounds():
    shapes = [{"type": "LineString", "coordinates": [[10, 1], [20, 5]]},
              {"type": "Point", "coordinates": [-3, 7]}]
    assert bounds(shapes) == (1, -3, 7, 20)
