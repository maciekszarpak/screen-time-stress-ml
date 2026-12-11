import sys
import unittest
from pathlib import Path

import numpy as np

# add the dashboard folder to the import path, so "import dashboard_logic" works from the tests folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import dashboard_logic as L  # noqa: E402

# features of the stress regression (the order is the order of the model's columns)
EXPECTED_FEATURES = ["device_hours_per_day", "phone_unlocks", "notifications_per_day", "social_media_mins",
                     "over_10h_screen_flag", "hours_over10", "sleep_hours", "physical_activity_days"]
# features of the classifier: set A + sleep
CLF_FEATURES = ["device_hours_per_day", "phone_unlocks", "notifications_per_day", "social_media_mins", "sleep_hours"]
# what the user types in the dashboard: the two derived features (flag, hours above 10 h) are computed by the logic
INPUT_COLUMNS = [c for c in EXPECTED_FEATURES if c not in ("over_10h_screen_flag", "hours_over10")]

ART = L.load_artifacts()   # loads the real saved models and the data (so the models must be trained first)
DF = ART["data"]
TYPICAL = {c: float(DF[c].median()) for c in INPUT_COLUMNS}      # typical person (medians)
TYPICAL["sleep_hours"] = 7.3


def risk(inputs):
    # shortcut: only the risk of high stress (0-1) for the given answers
    return L.predict(ART, inputs)["risk"]


class TestLoading(unittest.TestCase):
    def test_models_use_expected_features(self):
        # the saved models must use exactly the expected features in the expected order
        self.assertEqual(list(ART["reg"]["features"]), EXPECTED_FEATURES)
        self.assertEqual(list(ART["clf"]["features"]), CLF_FEATURES)

    def test_data_has_all_columns(self):
        # the processed data must contain every feature and the target
        for col in EXPECTED_FEATURES + ["stress_level"]:
            self.assertIn(col, DF.columns)

    def test_model_files_exist(self):
        # the two models used by the dashboard and the results table with the typical error of the regression
        self.assertTrue(L.REG_MODEL_FILE.exists())
        self.assertTrue(L.CLASS_MODEL_FILE.exists())
        self.assertTrue((L.REG_DIR / f"results_regression_{L.regression_label()}.csv").exists())

    def test_typical_error_is_reasonable(self):
        # MAE read from the results table: a value outside 1.5-3.5 would mean a wrong file or a broken model
        self.assertTrue(1.5 < ART["mae"] < 3.5)


class TestInputBuilding(unittest.TestCase):
    def test_columns_and_order(self):
        # build_input returns one row with exactly the columns of the model
        x = L.build_input(ART, TYPICAL, ART["reg"]["features"])
        self.assertEqual(list(x.columns), EXPECTED_FEATURES)
        self.assertEqual(len(x), 1)

    def test_flag_matches_training_data(self):
        # the flag computed in the dashboard must be the same as the column in the training data
        sample = DF.sample(300, random_state=1)
        for _, row in sample.iterrows():
            inputs = {c: row[c] for c in INPUT_COLUMNS}
            flag = L.build_input(ART, inputs, ART["reg"]["features"])["over_10h_screen_flag"].iloc[0]
            self.assertEqual(int(flag), int(row["over_10h_screen_flag"]))

    def test_hours_over10_matches_training_data(self):
        # hours above 10 h computed in the dashboard must be the same as the column in the training data
        sample = DF.sample(300, random_state=1)
        for _, row in sample.iterrows():
            inputs = {c: row[c] for c in INPUT_COLUMNS}
            value = L.build_input(ART, inputs, ART["reg"]["features"])["hours_over10"].iloc[0]
            self.assertAlmostEqual(float(value), float(row["hours_over10"]), places=6)

    def test_flag_threshold(self):
        # boundary of the flag: 10.0 h -> 0, 10.1 h -> 1
        below = L.build_input(ART, {**TYPICAL, "device_hours_per_day": 10.0}, EXPECTED_FEATURES)
        above = L.build_input(ART, {**TYPICAL, "device_hours_per_day": 10.1}, EXPECTED_FEATURES)
        self.assertEqual(int(below["over_10h_screen_flag"].iloc[0]), 0)   # exactly 10 h is not "over 10 h"
        self.assertEqual(int(above["over_10h_screen_flag"].iloc[0]), 1)


class TestPredictions(unittest.TestCase):
    def test_ranges(self):
        # for 200 real people the stress is in 1-10 and the risk in 0-1
        for _, row in DF.sample(200, random_state=2).iterrows():
            p = L.predict(ART, {c: row[c] for c in INPUT_COLUMNS})
            self.assertTrue(1 <= p["stress"] <= 10)
            self.assertTrue(0 <= p["risk"] <= 1)

    def test_risk_is_calibrated(self):
        # the mean predicted risk should be close to the real share of high stress in the data (about 33%)
        sample = DF.sample(500, random_state=3)
        mean_risk = np.mean([risk({c: r[c] for c in INPUT_COLUMNS}) for _, r in sample.iterrows()])
        real = (DF["stress_level"] >= L.HIGH_STRESS).mean()
        self.assertAlmostEqual(mean_risk, real, delta=0.04)

    def test_extreme_user_has_high_risk(self):
        # a person with everything unfavourable must get a risk above 70%
        heavy = {**TYPICAL, "device_hours_per_day": 15, "phone_unlocks": 300, "notifications_per_day": 1000,
                 "sleep_hours": 5, "physical_activity_days": 0}
        self.assertGreater(risk(heavy), 0.7)

    def test_healthy_user_has_low_risk(self):
        # a person with everything favourable must get a risk below 20%
        healthy = {**TYPICAL, "device_hours_per_day": 4, "phone_unlocks": 70, "notifications_per_day": 100,
                   "sleep_hours": 8.5, "physical_activity_days": 5}
        self.assertLess(risk(healthy), 0.2)


class TestDirections(unittest.TestCase):
    """Changing one input at a time: the direction must make sense."""

    def test_more_screen_time_raises_risk(self):
        self.assertGreater(risk({**TYPICAL, "device_hours_per_day": TYPICAL["device_hours_per_day"] + 2}),
                           risk(TYPICAL))

    def test_more_notifications_raise_risk(self):
        self.assertGreater(risk({**TYPICAL, "notifications_per_day": TYPICAL["notifications_per_day"] + 200}),
                           risk(TYPICAL))

    def test_more_unlocks_raise_risk(self):
        self.assertGreater(risk({**TYPICAL, "phone_unlocks": TYPICAL["phone_unlocks"] + 100}), risk(TYPICAL))

    def test_more_sleep_lowers_risk(self):
        self.assertLess(risk({**TYPICAL, "sleep_hours": TYPICAL["sleep_hours"] + 1}), risk(TYPICAL))

    def test_activity_does_not_change_risk(self):
        self.assertAlmostEqual(risk({**TYPICAL, "physical_activity_days": TYPICAL["physical_activity_days"] + 2}),
                               risk(TYPICAL), places=9)

    def test_more_activity_lowers_stress_estimate(self):
        more = L.predict(ART, {**TYPICAL, "physical_activity_days": TYPICAL["physical_activity_days"] + 2})
        self.assertLess(more["stress"], L.predict(ART, TYPICAL)["stress"])

    def test_social_media_alone_changes_little(self):
        # in the data social media alone is not related to stress: the change must be below 2 percentage points
        diff = risk({**TYPICAL, "social_media_mins": TYPICAL["social_media_mins"] + 100}) - risk(TYPICAL)
        self.assertLess(abs(diff), 0.02)


class TestThreshold(unittest.TestCase):
    def test_no_step_at_10_hours(self):
        # the classifier has no 10 h flag, so the risk grows smoothly through 10 h
        curve = L.risk_curve(ART, TYPICAL, hours_grid=np.array([9.5, 10.0, 10.5]))
        r = dict(zip(curve["hours"], curve["risk"]))
        before, after = r[10.0] - r[9.5], r[10.5] - r[10.0]
        self.assertGreater(before, 0)
        self.assertGreater(after, 0)
        self.assertLess(abs(after - before), 0.01)

    def test_curve_is_non_decreasing_overall(self):
        # the end of the risk curve (long screen time) is higher than its start (short screen time)
        curve = L.risk_curve(ART, TYPICAL)
        self.assertGreater(curve["risk"].iloc[-1], curve["risk"].iloc[0])


class TestTwentyFourHourRule(unittest.TestCase):
    def test_max_screen_hours(self):
        # the maximum screen time is 24 h minus sleep, but not more than 18 h
        self.assertEqual(L.max_screen_hours(9), 15)
        self.assertEqual(L.max_screen_hours(7), 17)
        self.assertEqual(L.max_screen_hours(5), 18)      # the slider limit is 18 h

    def test_curve_stops_at_the_maximum(self):
        # the risk curve never goes beyond the maximum screen time for the given sleep
        for sleep in (5, 7, 9, 11):
            curve = L.risk_curve(ART, {**TYPICAL, "sleep_hours": sleep})
            self.assertLessEqual(curve["hours"].max(), L.max_screen_hours(sleep) + 1e-9)

    def test_what_if_never_exceeds_24_hours(self):
        # long screen time and long sleep, then even more sleep requested: the sleep must be cut
        inputs = {**TYPICAL, "device_hours_per_day": 15, "sleep_hours": 9}
        new = L.scale_usage(inputs, 15)
        new["sleep_hours"] = float(np.clip(9 + 3, 3, min(11, 24 - new["device_hours_per_day"])))
        self.assertLessEqual(new["sleep_hours"] + new["device_hours_per_day"], 24)
        res = L.what_if(ART, inputs, hours_delta=0, sleep_delta=3)       # must not fail
        self.assertTrue(0 <= res["risk"] <= 1)


class TestWhatIf(unittest.TestCase):
    # a person with heavy use and short sleep: the what-if changes should lower the risk
    HEAVY = {**TYPICAL, "device_hours_per_day": 12, "phone_unlocks": 250, "notifications_per_day": 600,
             "sleep_hours": 6}

    def test_less_screen_time_lowers_risk(self):
        self.assertLess(L.what_if(ART, self.HEAVY, hours_delta=3)["risk"], risk(self.HEAVY))

    def test_more_sleep_lowers_risk(self):
        self.assertLess(L.what_if(ART, self.HEAVY, sleep_delta=2)["risk"], risk(self.HEAVY))

    def test_no_change_gives_the_same_result(self):
        # a scenario with no change must return exactly the current prediction
        self.assertAlmostEqual(L.what_if(ART, self.HEAVY)["risk"], risk(self.HEAVY), places=6)

    def test_scaling_keeps_habits_proportional(self):
        # half of the screen time -> half of the unlocks and social media, notifications unchanged
        new = L.scale_usage(self.HEAVY, 6)               # half of the screen time
        self.assertAlmostEqual(new["phone_unlocks"], self.HEAVY["phone_unlocks"] / 2)
        self.assertAlmostEqual(new["social_media_mins"], self.HEAVY["social_media_mins"] / 2)
        self.assertAlmostEqual(new["notifications_per_day"], self.HEAVY["notifications_per_day"])


class TestWarningsAndRecommendations(unittest.TestCase):
    def test_no_warnings_for_typical_user(self):
        # a typical person (medians) must not get any warning
        self.assertEqual(L.consistency_warnings(ART, TYPICAL), [])

    def test_warning_when_social_media_longer_than_screen_time(self):
        # 400 min of social media in 2 h of screen time is impossible
        bad = {**TYPICAL, "device_hours_per_day": 2, "social_media_mins": 400}
        self.assertTrue(any("Social media" in w for w in L.consistency_warnings(ART, bad)))

    def test_warning_when_sleep_and_screen_exceed_24_hours(self):
        # 16 h of screen + 9 h of sleep = 25 h
        bad = {**TYPICAL, "device_hours_per_day": 16, "sleep_hours": 9}
        self.assertTrue(any("24 hours" in w for w in L.consistency_warnings(ART, bad)))

    def test_recommendations_for_heavy_user(self):
        # 12 h of screen and 5 h of sleep must trigger both red recommendations
        titles = [r["title"] for r in L.recommendations(ART, {**TYPICAL, "device_hours_per_day": 12,
                                                              "sleep_hours": 5})]
        self.assertIn("Very long screen time", titles)
        self.assertIn("Short sleep", titles)

    def test_no_red_recommendations_for_healthy_user(self):
        # 4 h of screen and 8 h of sleep: no "high" level recommendation
        recs = L.recommendations(ART, {**TYPICAL, "device_hours_per_day": 4, "sleep_hours": 8})
        self.assertFalse(any(r["level"] == "high" for r in recs))

    def test_recommendations_sorted_by_importance(self):
        # the list is sorted: high, medium, info, ok
        order = {"high": 0, "medium": 1, "info": 2, "ok": 3}
        levels = [order[r["level"]] for r in L.recommendations(ART, {**TYPICAL, "device_hours_per_day": 12,
                                                                     "sleep_hours": 5})]
        self.assertEqual(levels, sorted(levels))


if __name__ == "__main__":
    unittest.main(verbosity=2)