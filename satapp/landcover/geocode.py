"""Place search with OpenStreetMap's Nominatim.

Usage policy: https://operations.osmfoundation.org/policies/nominatim/
At most one request per second, cached results, no search-as-you-type.
"""
import threading
import time

import requests

URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "satellite-land-classifier-demo/1.0"

_lock = threading.Lock()
_last_request = 0.0


def search(query):
    """Up to five matches as {"name", "lat", "lon", "geometry", "bounds"}."""
    global _last_request
    with _lock:  # shared by every session in this app process
        time.sleep(max(0.0, _last_request + 1.0 - time.monotonic()))
        try:
            response = requests.get(URL, params={"q": query, "format": "jsonv2", "limit": 5,
                                                "polygon_geojson": 1, "polygon_threshold": 0.005},
                                    headers={"User-Agent": USER_AGENT}, timeout=15)
        finally:
            _last_request = time.monotonic()
    response.raise_for_status()
    results = []
    for r in response.json():
        south, north, west, east = map(float, r["boundingbox"])
        results.append({"name": r["display_name"], "lat": float(r["lat"]), "lon": float(r["lon"]),
                        "geometry": r.get("geojson"), "bounds": (south, west, north, east)})
    return results
