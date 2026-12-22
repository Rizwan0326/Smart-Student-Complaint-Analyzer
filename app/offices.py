"""Department names stored so an administrator can rename an office."""

from ml.prediction import CATEGORY_DEPARTMENT_MAP
from app.models import db, Complaint, DepartmentOffice, User


def category_names():
    return list(CATEGORY_DEPARTMENT_MAP.keys())


def ensure_departments():
    """Insert a routing row only when that category has no office yet.

    A renamed office keeps its category, so startup does not recreate the
    previous name. Existing complaint rows are not edited.
    """
    offices = DepartmentOffice.query.all()
    categories = {office.category for office in offices}
    names = {office.name for office in offices}
    added = False
    for category, name in CATEGORY_DEPARTMENT_MAP.items():
        if category in categories or name in names:
            continue
        db.session.add(DepartmentOffice(name=name, category=category))
        categories.add(category)
        names.add(name)
        added = True
    if added:
        db.session.commit()


def department_for_category(category):
    """Return the stored office for a category, or the built-in fallback."""
    try:
        offices = (
            DepartmentOffice.query.filter_by(category=category)
            .order_by(DepartmentOffice.id.asc())
            .all()
        )
    except Exception:
        offices = []
    if offices:
        default_name = CATEGORY_DEPARTMENT_MAP.get(category)
        renamed = [office for office in offices if office.name != default_name]
        chosen = renamed[-1] if renamed else offices[0]
        return chosen.name
    return CATEGORY_DEPARTMENT_MAP.get(category, "Admissions & Registration Office")


def department_names(extra=None):
    names = [
        office.name
        for office in DepartmentOffice.query.order_by(DepartmentOffice.name).all()
    ]
    if not names:
        names = list(dict.fromkeys(CATEGORY_DEPARTMENT_MAP.values()))
    if extra and extra not in names:
        names.append(extra)
    return names


def rename_department(office, new_name):
    """Rename an office and the stored label on complaints and staff. Rows are not deleted."""
    new_name = (new_name or "").strip()
    if not new_name or new_name == office.name:
        return False, "Enter a different department name."
    taken = DepartmentOffice.query.filter(
        DepartmentOffice.name == new_name,
        DepartmentOffice.id != office.id,
    ).first()
    if taken is not None:
        return False, "That department name is already in use."
    old_name = office.name
    Complaint.query.filter_by(department=old_name).update(
        {Complaint.department: new_name},
        synchronize_session=False,
    )
    User.query.filter_by(department=old_name).update(
        {User.department: new_name},
        synchronize_session=False,
    )
    office.name = new_name
    db.session.commit()
    return True, f"{old_name} is now named {new_name}."
