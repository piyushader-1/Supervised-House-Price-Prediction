"""Unit tests for reusable preprocessing helpers and model readiness checks."""

import numpy as np

from src.preprocessing import (
    convert_sqft_to_num,
    extract_bhk,
    format_indian_currency,
    normalize_text,
    parse_price_to_lakhs,
    simplify_availability,
)


def test_parse_price_to_lakhs():
    assert parse_price_to_lakhs("₹39.07 Lakh") == 39.07
    assert parse_price_to_lakhs("₹1.20 Crore") == 120.0
    assert np.isnan(parse_price_to_lakhs("invalid"))


def test_convert_sqft_to_num():
    assert convert_sqft_to_num("1056") == 1056.0
    assert convert_sqft_to_num("2100 - 2850") == 2475.0
    assert convert_sqft_to_num("100Sq. Yards") == 900.0
    assert convert_sqft_to_num("1Acres") == 43560.0


def test_extract_bhk():
    assert extract_bhk("2 BHK") == 2.0
    assert extract_bhk("4 Bedroom") == 4.0
    assert extract_bhk("1 RK") == 1.0


def test_normalize_and_availability():
    assert normalize_text("Super built-up  Area") == "Super built-up Area"
    assert normalize_text(" Thanisandra") == "Thanisandra"
    assert simplify_availability("Ready To Move") == "Ready To Move"
    assert simplify_availability("19-Dec") == "Under Construction"


def test_format_indian_currency():
    assert format_indian_currency(45.5) == "₹45.50 Lakh"
    assert format_indian_currency(125.0) == "₹1.25 Crore"
