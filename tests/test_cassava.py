"""Port of tests/testthat/test-cassava.R."""
import re

import numpy as np

from pygosset.datasets import cassava

LEGACY = ["id", "option_a", "option_b", "option_c", "country", "gender", "age", "consumption",
          "consumptionform", "colour_pos", "colour_neg", "smoothness_pos", "smoothness_neg",
          "mouldability_pos", "mouldability_neg", "stretchability_pos", "stretchability_neg",
          "taste_pos", "taste_neg", "odour_pos", "odour_neg", "firmness_pos", "firmness_neg",
          "overall_pos", "overall_neg", "reason_like", "reason_dislike"]
SURVEY = ["latitude", "longitude", "marital_status", "occupation"]


def test_cassava_keeps_its_27_original_columns_in_place():
    c = cassava()
    assert len(c) == 1000
    assert list(c.columns[:27]) == LEGACY


def test_cassava_has_the_four_survey_variables_after_the_original_ones():
    c = cassava()
    assert list(c.columns[27:31]) == SURVEY
    assert c["latitude"].dtype == float and c["longitude"].dtype == float


def test_coordinates_fall_inside_the_country_and_state_of_each_record():
    c = cassava()
    assert not c["latitude"].isna().any() and not c["longitude"].isna().any()
    assert np.allclose(c["latitude"], c["latitude"].round(2))
    cam = c["country"] == "Cameroon"
    assert ((c.latitude[cam] > 3.5) & (c.latitude[cam] < 5.2)).all()
    assert ((c.longitude[cam] > 9.3) & (c.longitude[cam] < 10.6)).all()
    assert c["id"].map(lambda v: bool(re.match(r"^(8689c5ca397v|1a0d475458cv|5bb32037a69v)-[0-9]+$",
                                               v))).all()
    assert not c["id"].duplicated().any()
    osun = c["id"].str.startswith("1a0d475458cv-")
    benue = c["id"].str.startswith("5bb32037a69v-")
    assert osun.sum() == 300 and benue.sum() == 300
    assert (c.longitude[osun] < 6).all() and (c.longitude[benue] > 7.5).all()


def test_marital_status_and_occupation_hold_the_documented_classes():
    c = cassava()
    cam = c["country"] == "Cameroon"
    assert c.marital_status[cam].isna().all()
    assert set(c.marital_status[~cam]) == {"Married", "Single", "Widow(er)"}
    assert set(c.occupation) == {"Farming", "Self-employed off farm", "Salaried employment",
                                 "Student", "Housewife", "Other"}
