# Dataset

File: `data/complaints_dataset.csv`

Columns: `text`, `category`, `priority`.

The file has 631 sample complaints, at least 100 in each of the six categories below. They were written for this project. They are not real Air University records. The earlier twelve-category file is kept as `data/complaints_dataset_12cat.csv`.

## Labelling guidelines

A second pass uses the same written rules. The priority label does not depend on the category name.

| Label | Rule |
|---|---|
| High | The problem blocks a time-critical academic or financial activity, such as an exam, a fee deadline, or registration closing tomorrow, or it affects many students. Safety wording such as a live wire, fire, or no electricity is also High. |
| Medium | The problem disrupts a class, laboratory, or service, but a workaround exists. Typical wording is not working, broken, slow, unavailable, or delayed. |
| Low | A minor inconvenience or a general question, with none of the High or Medium cues. |

| Category | What belongs here | Recommended department |
|---|---|---|
| Technical Support | Wi-Fi, internet, portal, LMS, email, or lab network | IT Department |
| Fee & Payment | Voucher, challan, tuition, refund, or fine | Finance / Accounts Office |
| Admissions & Registration | Registration, section, enrolment, or document verification | Admissions & Registration Office |
| Attendance | Absent marks, shortage, or eligibility attendance | Academic Affairs / Department Office |
| Classroom & Laboratory Facilities | Projector, air conditioning, fan, furniture, or lab equipment | Facilities & Maintenance |
| Academic & Examination | Result, exam, hall ticket, transcript, or re-evaluation | Examination Section |
