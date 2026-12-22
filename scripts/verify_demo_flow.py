"""End-to-end demo check against a temporary database.

This script does not open instance/database.db and does not add rows there.
"""

import os
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEMP_DB = Path(tempfile.mkdtemp(prefix="complaint-demo-")) / "verify.db"
os.environ["DATABASE_URL"] = "sqlite:///" + TEMP_DB.as_posix()
os.environ["SEED_DEMO_ACCOUNTS"] = "1"
os.environ["FLASK_ENV"] = "development"
sys.path.insert(0, str(BASE_DIR))

from app import create_app
from app.models import Complaint, db
from ml.prediction import analyze_complaint

app = create_app("development")


def _assert_page(response, marker, step):
    body = response.get_data(as_text=True)
    assert response.status_code == 200, f"{step} returned {response.status_code}"
    assert marker in body, f"{step} did not show {marker!r}"
    assert "Invalid email or password" not in body, f"{step} stayed on the login error"


def test_full_demo_flow():
    print("Temporary database:", TEMP_DB)
    client = app.test_client()
    sample = "The university Wi-Fi is not working in the computer lab."

    home = client.get("/")
    _assert_page(home, "Home", "home")
    assert "About" in home.get_data(as_text=True)
    assert "Contact" in home.get_data(as_text=True)
    print("[+] Home page shows the public sections")
    token = _csrf(home.get_data(as_text=True))

    preview = analyze_complaint(sample)
    api_result = client.post(
        "/api/analyze",
        json={"text": sample},
        headers={"X-CSRFToken": token},
    )
    assert api_result.status_code == 200
    data = api_result.get_json()
    assert data["category"] == preview["category"]
    assert data["department"] == preview["department"]
    assert data["priority"] == preview["priority"]
    assert data["department"] != "Maintenance Department"
    print(f"[+] NLP {data['category']} -> {data['department']} ({data['priority']})")

    student_login = client.post(
        "/login",
        data={
            "email": "242715@students.au.edu.pk",
            "password": "Student@123",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    _assert_page(student_login, "Student Dashboard", "student login")
    print("[+] Student signed in")

    submit = client.post(
        "/student/complaints/new",
        data={
            "title": "Laboratory Wi-Fi outage",
            "description": sample,
            "location": "Computer lab",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    _assert_page(submit, "Laboratory Wi-Fi outage", "complaint submission")
    with app.app_context():
        stored = Complaint.query.filter_by(title="Laboratory Wi-Fi outage").one()
        assert stored.category == preview["category"]
        assert stored.department == preview["department"]
        assert stored.priority == preview["priority"]
        complaint_id = stored.id
        department = stored.department
    print(f"[+] Complaint #{complaint_id} saved in {department}")

    client.get("/logout")
    staff_login = client.post(
        "/login",
        data={
            "email": "100002@students.au.edu.pk",
            "password": "Staff@123",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    _assert_page(staff_login, "IT Department", "staff login")
    if department == "IT Department":
        staff_update = client.post(
            f"/staff/complaints/{complaint_id}/update",
            data={
                "status": "In Progress",
                "response": "The network team is checking the laboratory access point.",
                "csrf_token": token,
            },
            follow_redirects=True,
        )
        _assert_page(staff_update, "updated", "staff update")
        print("[+] Staff updated the department complaint")

    client.get("/logout")
    admin_login = client.post(
        "/login",
        data={
            "email": "100001@students.au.edu.pk",
            "password": "Admin@123",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    _assert_page(admin_login, "Administrative Overview", "admin login")
    admin_update = client.post(
        f"/admin/complaints/{complaint_id}/update",
        data={
            "status": "Resolved",
            "department": department,
            "admin_response": "The laboratory connection has been restored.",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    _assert_page(admin_update, "updated successfully", "admin update")
    analytics = client.get("/admin/analytics")
    _assert_page(analytics, "Analytics", "admin analytics")
    print("[+] Admin resolved the complaint and opened analytics")

    client.get("/logout")
    client.post(
        "/login",
        data={
            "email": "242715@students.au.edu.pk",
            "password": "Student@123",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    detail = client.get(f"/student/complaints/{complaint_id}")
    _assert_page(detail, "Resolved", "student status")
    print("[+] Student can see the resolved status")
    print("Demo flow passed on the temporary database.")


def _csrf(html):
    for marker in ('name="csrf-token" content="', 'name="csrf_token" value="'):
        start = html.find(marker)
        if start == -1:
            continue
        start += len(marker)
        end = html.find('"', start)
        return html[start:end]
    return ""


if __name__ == "__main__":
    test_full_demo_flow()
