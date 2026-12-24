"""Streamlit entry point: the menu. Each page lives in the satapp package."""
import streamlit as st

from satapp.globe import globe_page
from satapp.landcover.page import map_page, results_page, upload_page
from satapp.ocean.page import ocean_page
from satapp.wildfire.page import wildfire_page

AREAS = {"Map": map_page, "Upload an image": upload_page, "Model results": results_page,
         "Ocean currents": ocean_page, "Wildfire risk": wildfire_page,
         "Live Earth": globe_page}

st.set_page_config(page_title="Satellite Image Classifier", page_icon="🛰️", layout="wide")
st.title("Satellite Image Classifier")
st.sidebar.title("Menu")
AREAS[st.sidebar.radio("Area", list(AREAS))]()
