"""The six proposal categories map to the six proposal offices."""

from ml.prediction import CATEGORY_DEPARTMENT_MAP, assign_department

EXPECTED_DEPARTMENTS = {
    "Technical Support": "IT Department",
    "Fee & Payment": "Finance / Accounts Office",
    "Admissions & Registration": "Admissions & Registration Office",
    "Attendance": "Academic Affairs / Department Office",
    "Classroom & Laboratory Facilities": "Facilities & Maintenance",
    "Academic & Examination": "Examination Section",
}


def test_six_categories_map_to_the_proposal_offices():
    assert set(CATEGORY_DEPARTMENT_MAP) == set(EXPECTED_DEPARTMENTS)
    for category, department in EXPECTED_DEPARTMENTS.items():
        assert (
            assign_department(category, "Please review this complaint.") == department
        )


def test_unknown_category_goes_to_the_registration_office():
    assert assign_department("Not A Category", "The projector is not working.") == (
        "Admissions & Registration Office"
    )
