"""Smoke tests verifying Streamlit app and all 7 pages render without exceptions."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from src.weather_api import WeatherAPIError

ROOT_DIR = Path(__file__).resolve().parent.parent

PAGE_FILES = [
    ROOT_DIR / "app.py",
    ROOT_DIR / "pages" / "1_Dashboard.py",
    ROOT_DIR / "pages" / "2_Historical_Analysis.py",
    ROOT_DIR / "pages" / "3_AI_Prediction.py",
    ROOT_DIR / "pages" / "4_Model_Performance.py",
    ROOT_DIR / "pages" / "5_Weather_Insights.py",
    ROOT_DIR / "pages" / "6_Dataset_Management.py",
    ROOT_DIR / "pages" / "7_About.py",
]


@pytest.mark.parametrize("page_path", PAGE_FILES, ids=lambda p: p.name)
def test_streamlit_pages_render_without_error(page_path: Path):
    """Run each Streamlit page offline (mocking network error -> fallback baseline) and assert no exceptions."""
    with patch("src.ui_helpers.fetch_historical_weather", side_effect=WeatherAPIError("Offline test mode")):
        at = AppTest.from_file(str(page_path), default_timeout=25)
        at.run()
        assert not at.exception, f"Page {page_path.name} raised exception: {at.exception}"
