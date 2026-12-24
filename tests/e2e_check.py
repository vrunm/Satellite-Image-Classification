"""Browser test against live services: search, click the map, get a result."""
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 1800})
    try:
        page.goto("http://localhost:8501")
        page.get_by_role("textbox", name="Place").fill("Lake Geneva")
        page.get_by_role("button", name="Search").click()
        page.get_by_text("Search results © OpenStreetMap").wait_for(timeout=60_000)
        page.wait_for_timeout(5000)
        page.frame_locator("iframe[title*='st_folium']").locator(".leaflet-container").click()
        page.get_by_text("Summer image from").wait_for(timeout=120_000)
        page.wait_for_timeout(5000)
        page.screenshot(path="search.png", full_page=True)

        page.get_by_text("Browse major places").click()
        for label, value in (("Type of place", "Deserts"), ("Place (", "Sahara")):
            page.get_by_role("combobox", name=label).click()
            page.keyboard.type(value)
            page.keyboard.press("Enter")
            page.wait_for_timeout(8000)
        assert page.get_by_text("Summer image from").count() == 0, "old result still shown"
        print("ok")
    finally:
        page.screenshot(path="map.png", full_page=True)
        browser.close()
