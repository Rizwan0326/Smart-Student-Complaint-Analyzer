"""Build the synthetic multi-label complaint dataset.

The rows are generated campus examples, not private student records.
Related wordings share a group_id so they stay in the same split.
"""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from pathlib import Path

from ml.prediction import CATEGORY_DEPARTMENT_MAP

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "multilabel_complaints.csv"
PROPOSAL = ROOT / "data" / "complaints_dataset.csv"
SEED = 42
CATEGORIES = list(CATEGORY_DEPARTMENT_MAP.keys())

ENGLISH_ISSUES = {
    "Technical Support": [
        "the library Wi-Fi keeps dropping during online quizzes",
        "the student portal password reset email never arrives",
        "the LMS login page returns a server error",
        "the computer lab internet is disconnected",
        "the university email inbox will not load attachments",
        "the campus router in block C is offline",
        "the online lecture stream buffers every few minutes",
        "the VPN client cannot connect from the hostel",
        "the biometric attendance device cannot reach the server",
        "the examination portal times out before hall tickets download",
        "the printer queue in the IT help desk is stuck",
        "the campus DNS lookup fails for the results website",
        "the computer lab machines freeze after login",
        "the wireless access point outside seminar room 4 is dead",
        "the student ID card reader at the library gate is offline",
        "the software license for the CAD lab has expired",
        "the hostel Wi-Fi password posted last week no longer works",
        "the faculty portal two-factor code is not being sent",
        "the campus website search returns a blank page",
        "the network drive for assignment uploads is unreachable",
        "the projector HDMI feed from the lectern computer has no signal",
        "the IT ticket for a locked student account is unanswered",
        "the laboratory switch is dropping packets during practicals",
        "the campus app crashes when opening the timetable",
        "the shared computer in the reading room cannot print",
        "the internet speed in the girls hostel is too slow for classes",
        "the email quota is full and official notices bounce",
        "the online fee receipt page fails after payment confirmation",
        "the classroom smart board cannot join the campus network",
        "the help-desk remote session disconnects mid-repair",
        "the student portal session expires before registration finishes",
        "the campus Wi-Fi SSID is visible but authentication fails",
        "the computer lab antivirus update blocked the compiler",
        "the results website certificate warning blocks login",
        "the library catalogue terminal cannot reach the database",
        "the hostel LAN cable sockets have no link light",
        "the online attendance upload from the department fails",
        "the campus firewall blocks the programming contest site",
        "the student email alias is missing after the domain change",
        "the lecture recording portal will not play saved videos",
        "the IT office closed the ticket without restoring access",
        "the campus Wi-Fi works in the cafeteria but not in labs",
        "the password reset kiosk is stuck on a loading screen",
        "the computer lab keyboard mapping is broken after the image update",
        "the university mailbox rejects messages larger than 2 MB",
        "the wireless printer in the department office is unreachable",
        "the student portal captcha never loads on campus Wi-Fi",
        "the network outage notice was posted after classes had already started",
    ],
    "Fee & Payment": [
        "the semester tuition voucher still shows unpaid after the bank transfer",
        "the paid challan receipt is missing from the fee portal",
        "the accounts office has not processed the refund request",
        "a late fee was added even though the challan was paid on time",
        "the duplicate tuition payment has not been reversed",
        "the scholarship amount is missing from the fee portal",
        "the bank payment sent to accounts is not matched to my roll number",
        "the fine waiver request has received no reply",
        "the hostel mess charges were billed twice this month",
        "the installment plan was cancelled without notice",
        "the fee challan downloaded with the wrong amount",
        "the accounts counter refused the paid stamp because the portal lagged",
        "the transport fee was charged after I opted out",
        "the examination fee is still pending on the admit card",
        "the security deposit refund is delayed past the stated date",
        "the fee portal shows a balance that does not match the bank SMS",
        "the challan expiry date passed while the payment was in process",
        "the accounts office asked for a second payment of the same voucher",
        "the library fine remains after the book was returned",
        "the online payment gateway deducted money but issued no receipt",
        "the sibling discount was not applied to the tuition voucher",
        "the fee concession form was lost after submission",
        "the hostel security deposit is still listed as outstanding",
        "the late surcharge appeared overnight without an email",
        "the paid laboratory fee is not reflected on the clearance form",
        "the accounts statement omits last month's verified payment",
        "the challan number changed after I had already paid",
        "the fee portal will not accept the transaction ID",
        "the scholarship hold is blocking the remaining tuition",
        "the duplicate hostel invoice needs to be cancelled",
        "the bank draft was deposited but the ledger is unchanged",
        "the accounts office closed before I could submit the paid challan",
        "the fee reminder ignored the payment made yesterday",
        "the clearance slip still lists an unpaid sports fee",
        "the refund of the extra credit-hour charge is pending",
        "the tuition voucher QR code does not match the printed amount",
        "the accounts portal logged me out before the receipt downloaded",
        "the unpaid status is blocking examination form submission",
        "the fee installment receipt has the wrong student name",
        "the waiver for the medical emergency has not been applied",
        "the campus card top-up did not appear in the wallet",
        "the accounts office asked me to pay a fee I already settled",
        "the challan printout is missing the official stamp",
        "the payment deadline notice arrived after the due date",
        "the fee portal currency display is incorrect for the voucher",
        "the hostel dues were added to tuition without an itemized list",
        "the paid amount was posted to another student's ledger",
        "the accounts helpline cannot locate the transaction reference",
    ],
    "Admissions & Registration": [
        "course registration is still closed for my section",
        "the section change request has not been approved",
        "admission document verification is stuck at the desk",
        "the enrolment form was returned for a missing signature",
        "two registered sections clash on Tuesday morning",
        "the migration certificate submission has no acknowledgement",
        "add and drop registration will not save my choices",
        "the new student enrolment file is incomplete in the portal",
        "the elective I selected disappeared after the deadline",
        "the registration portal shows my programme as undeclared",
        "the credit-hour limit blocked a required laboratory course",
        "the advisor approval for overload registration is pending",
        "the transfer credit evaluation has not been posted",
        "the admission offer letter details do not match the portal",
        "the roll number was not issued after fee confirmation",
        "the waitlist for the morning section never moved",
        "the registration hold remains after documents were verified",
        "the course I dropped is still on the timetable",
        "the department refused the section swap without a written reason",
        "the admission portal rejected a scanned CNIC that is readable",
        "the enrolment appointment slot was cancelled without a new date",
        "the registered courses do not appear on the student card",
        "the prerequisite check failed even though the course was passed",
        "the registration window closed while the portal was down",
        "the hostel allocation is missing from the admission packet",
        "the programme transfer request has no status update",
        "the add-course request was marked duplicate by mistake",
        "the registration confirmation email never arrived",
        "the section capacity shows seats but enrolment is blocked",
        "the admission fee confirmation is not linked to my application",
        "the course repeat registration was rejected incorrectly",
        "the department coordinator has not released the elective list",
        "the enrolment photo upload fails every time",
        "the registration slip lists a course I never selected",
        "the admission desk asked for originals that were already submitted",
        "the late registration request is unanswered",
        "the portal will not let me register for the makeup laboratory",
        "the student number on the admission letter is mistyped",
        "the cross-department registration needs a signature that is delayed",
        "the waitlisted course was given to a later applicant",
        "the registration freeze was applied without an explanation",
        "the admission interview result is missing from the portal",
        "the course catalogue code changed and my registration vanished",
        "the enrolment form cannot be printed for the department stamp",
        "the registration advisor is unavailable during the add-drop week",
        "the portal shows me as not enrolled after documents were accepted",
        "the section merge notice arrived after I had already registered",
        "the admission file is waiting for a stamp from two offices",
    ],
    "Attendance": [
        "my lecture attendance is marked absent for a class I attended",
        "the shortage percentage is higher than the signed sheet",
        "Monday's absent mark was entered after the biometric scan",
        "the eligibility attendance count excludes a medical leave",
        "the laboratory attendance sheet is missing my name",
        "attendance after approved medical leave is still short",
        "the biometric attendance record did not save this morning",
        "the department attendance list shows the wrong section",
        "a present mark was changed to absent without notice",
        "the attendance portal still shows last week's shortage",
        "the teacher marked the whole row absent during a fire drill",
        "my attendance is locked even though the correction form was signed",
        "the practical attendance was not uploaded by the instructor",
        "the attendance SMS reports an absence I can disprove",
        "the shortage warning arrived even though I am above 75 percent",
        "the attendance sheet for the makeup class was never posted",
        "the biometric device failed and the manual list was ignored",
        "the attendance percentage dropped after a holiday was counted",
        "the department office cannot find the signed attendance correction",
        "the lecture I attended online was recorded as absent",
        "the attendance freeze is blocking examination form submission",
        "the roll-call skipped my name because the list was outdated",
        "the attendance portal logs me into another student's record",
        "the laboratory session attendance was marked before the class started",
        "the approved sports duty is still counted as absence",
        "the attendance correction deadline passed while the office was closed",
        "the teacher uploaded attendance for the wrong date",
        "the shortage list includes a course I already dropped",
        "the attendance barcode scan failed at the classroom door",
        "the department posted attendance two weeks late",
        "the medical certificate was accepted but attendance was not updated",
        "the attendance summary omits two present lectures",
        "the biometric log shows entry but the portal shows absent",
        "the attendance appeal has no acknowledgement number",
        "the class representative list does not match the official sheet",
        "the attendance percentage is blank on the student portal",
        "the instructor marked absent because the camera was off",
        "the attendance record still shows last semester's shortage",
        "the department asked me to resubmit a correction already filed",
        "the attendance lock was applied before the appeal was heard",
        "the practical group attendance was copied from another batch",
        "the morning lecture attendance disappeared after the evening upload",
        "the attendance portal times out before I can download the report",
        "the shortage notice lists a course code I am not registered in",
        "the attendance sheet uses an old roll number",
        "the approved leave was entered as unpaid absence",
        "the attendance count jumped after a duplicate upload",
        "the classroom attendance QR code expired before the lecture ended",
    ],
    "Classroom & Laboratory Facilities": [
        "the classroom projector lamp is dead",
        "the laboratory air conditioner is not cooling",
        "the classroom ceiling fan is making a grinding noise",
        "a laboratory stool is broken and unsafe to sit on",
        "the whiteboard in classroom 12 cannot be cleaned",
        "the microscope in the biology laboratory is out of focus",
        "the classroom benches are loose and wobble",
        "the power socket beside the laboratory bench is sparking",
        "the classroom lights flicker during afternoon lectures",
        "the laboratory fume hood is not extracting air",
        "the classroom door lock is jammed from the inside",
        "the laboratory distilled water tap is leaking",
        "the classroom windows will not close during rain",
        "the laboratory gas valve is stiff and smells of gas",
        "the classroom public address speaker is silent",
        "the laboratory weighing balance is not calibrated",
        "the classroom curtains are torn and sunlight blinds the screen",
        "the laboratory emergency shower has no water pressure",
        "the classroom clock is stopped and exams cannot be timed",
        "the laboratory refrigerator is not holding temperature",
        "the classroom floor tiles are cracked near the entrance",
        "the laboratory eyewash station is blocked",
        "the classroom air is stale because the exhaust fan failed",
        "the laboratory computer benches have exposed wiring",
        "the classroom lectern microphone is dead",
        "the laboratory stools are too few for the enrolled batch",
        "the classroom blinds are stuck halfway",
        "the laboratory sink drain is clogged",
        "the classroom heater is blowing cold air",
        "the laboratory chemical cabinet lock is broken",
        "the classroom chairs are missing after the furniture move",
        "the laboratory first-aid box is empty",
        "the classroom projector screen is torn",
        "the laboratory oscilloscope will not power on",
        "the classroom notice board fell off the wall",
        "the laboratory water bath is leaking onto the bench",
        "the classroom AC remote is missing and the room is hot",
        "the laboratory stools have sharp broken edges",
        "the classroom whiteboard markers and duster are unavailable",
        "the laboratory fire extinguisher inspection tag is expired",
        "the classroom socket behind the lectern has no power",
        "the laboratory ventilation fan is noisy and ineffective",
        "the classroom carpet is wet from a ceiling leak",
        "the laboratory glassware cupboard door is off its hinge",
        "the classroom seating plan cannot be followed because benches are missing",
        "the laboratory emergency exit is blocked by stored boxes",
        "the classroom fan regulator is stuck on high",
        "the laboratory bench gas tap is leaking",
    ],
    "Academic & Examination": [
        "my examination result is missing from the portal",
        "the hall ticket cannot be downloaded",
        "the marks sheet lists the wrong course grade",
        "the midterm paper was not returned after evaluation",
        "the rechecking request has no status update",
        "the examination seating plan shows another student's room",
        "the transcript request is delayed past the promised date",
        "the grade appeal was closed without a written reply",
        "the practical examination marks are blank",
        "the result card omits a passed laboratory course",
        "the examination form was rejected after fee confirmation",
        "the supplementary examination date clashes with another paper",
        "the answer script photocopy has not been provided",
        "the GPA on the portal does not match the printed result",
        "the examination centre allocation changed the night before",
        "the invigilator collected the script before time was called",
        "the course outline for the final examination was never shared",
        "the result notification email never arrived",
        "the examination hall had no clock and extra time was refused",
        "the incomplete grade remains after the makeup test",
        "the degree verification letter is waiting for a signature",
        "the examination timetable lists two papers at the same hour",
        "the internal assessment marks were not uploaded",
        "the result freeze is blocking the transcript",
        "the examination admit card shows the wrong photograph",
        "the paper rechecking fee was paid but the request vanished",
        "the viva voce schedule was posted after the slot had passed",
        "the course instructor has not released quiz marks",
        "the examination seating chart lists a closed classroom",
        "the official transcript still shows an old surname",
        "the result withheld notice has no reason attached",
        "the makeup examination registration closed early",
        "the marks uploaded for another section appear on my result",
        "the examination script bundle for my course is missing",
        "the grade change form was lost between offices",
        "the final result is locked even though dues are clear",
        "the examination instructions contradicted the course outline",
        "the practical examiner did not record attendance at the viva",
        "the result portal shows fail for a course I passed",
        "the examination seating was changed after I reached the hall",
        "the incomplete laboratory grade is blocking graduation clearance",
        "the course repeat result was not merged into the transcript",
        "the examination office cannot locate the submitted form",
        "the published answer key does not match the graded paper",
        "the result SMS contains another student's GPA",
        "the examination hall invigilation list omitted my roll number",
        "the transcript courier tracking has not updated",
        "the academic warning letter cites a course I never took",
    ],
}

ROMAN_ISSUES = {
    "Technical Support": [
        "library ka wifi do din se nahi chal raha",
        "student portal ka password reset nahi ho raha",
        "LMS login page error de raha hai",
        "computer lab ka internet band hai",
        "university email attachments nahi khul rahi",
        "hostel wifi ka password kaam nahi kar raha",
        "campus app timetable kholte hi crash ho jati hai",
        "examination portal hall ticket download nahi karne de raha",
        "lab computers login ke baad freeze ho jate hain",
        "wifi dikhai de raha hai lekin connect nahi ho raha",
        "results website login nahi ho rahi",
        "IT ticket lock account ka abhi tak jawab nahi aaya",
    ],
    "Fee & Payment": [
        "semester fee jama kar di hai lekin portal unpaid dikha raha hai",
        "challan ki receipt fee portal par nahi aa rahi",
        "accounts office refund request process nahi kar raha",
        "late fee lag gayi hai jabke payment time par hui thi",
        "duplicate tuition payment wapas nahi hui",
        "scholarship amount fee portal par missing hai",
        "bank payment mere roll number se match nahi ho rahi",
        "hostel mess charges is mahine double bill ho gaye",
        "examination fee admit card par pending dikh rahi hai",
        "online payment kat gayi lekin receipt nahi mili",
        "fee portal transaction ID accept nahi kar raha",
        "accounts ledger par meri payment post nahi hui",
    ],
    "Admissions & Registration": [
        "course registration abhi tak band hai",
        "section change request approve nahi hui",
        "admission documents verify nahi ho rahe",
        "enrolment form missing signature ki wajah se wapas aa gaya",
        "do registered sections ka time clash ho raha hai",
        "add drop registration meri choices save nahi kar rahi",
        "roll number fee confirm hone ke baad bhi nahi mila",
        "registration portal programme undeclared dikha raha hai",
        "waitlist morning section ki move nahi ho rahi",
        "course drop karne ke baad bhi timetable par hai",
        "registration window portal down hone ke dauran band ho gayi",
        "admission letter par student number galat likha hai",
    ],
    "Attendance": [
        "meri attendance galat lagi hui hai",
        "lecture attend kiya lekin absent mark hai",
        "shortage percentage signed sheet se zyada hai",
        "medical leave ke baad bhi attendance short dikh rahi hai",
        "lab attendance sheet par mera naam nahi hai",
        "biometric record subah save nahi hua",
        "present mark baghair notice ke absent kar diya gaya",
        "attendance portal pichle hafte ki shortage dikha raha hai",
        "makeup class ki attendance post nahi hui",
        "department office signed correction dhoond nahi pa raha",
        "online lecture attend ki lekin absent record hua",
        "attendance freeze examination form rok raha hai",
    ],
    "Classroom & Laboratory Facilities": [
        "classroom ka projector band hai",
        "lab ka AC cooling nahi kar raha",
        "classroom ka pankha awaaz kar raha hai",
        "lab stool toota hua hai aur baithna safe nahi",
        "classroom 12 ka whiteboard saaf nahi ho raha",
        "biology lab ka microscope focus nahi ho raha",
        "classroom benches hil rahi hain",
        "lab bench ke paas socket se spark aa raha hai",
        "classroom lights afternoon lecture mein flicker karti hain",
        "lab fume hood hawa nahi nikaal raha",
        "classroom ka darwaza andar se jam hai",
        "lab sink ka drain band hai",
    ],
    "Academic & Examination": [
        "mera examination result portal par missing hai",
        "hall ticket download nahi ho raha",
        "marks sheet par galat grade likha hai",
        "midterm paper evaluation ke baad wapas nahi mila",
        "rechecking request ka koi status nahi",
        "seating plan par doosre student ka room hai",
        "transcript request promised date ke baad bhi pending hai",
        "grade appeal baghair jawab ke band ho gayi",
        "practical examination marks blank hain",
        "result card par passed lab course missing hai",
        "GPA portal aur printed result mein match nahi kar raha",
        "internal assessment marks upload nahi hue",
    ],
}

MIXED_ISSUES = {
    "Technical Support": [
        "Library wifi nahi chal raha and the LMS login page is also failing.",
        "Student portal password reset nahi ho raha because the email never arrives.",
        "Computer lab internet band hai and the compiler cannot be downloaded.",
        "Campus app crash ho rahi hai when I open the timetable.",
        "Hostel wifi password kaam nahi kar raha and online class cannot start.",
        "Examination portal timeout ho raha hai before the hall ticket downloads.",
    ],
    "Fee & Payment": [
        "Fee jama kar di hai but the portal still shows unpaid.",
        "Challan receipt missing hai and the accounts office asked for another payment.",
        "Scholarship amount nahi aaya and the remaining tuition is blocked.",
        "Late fee lag gayi hai although the bank SMS confirms payment.",
        "Refund request pending hai and the ledger was not updated.",
        "Examination fee unpaid dikh rahi hai even after the voucher was stamped.",
    ],
    "Admissions & Registration": [
        "Course registration band hai and the add-drop window already closed.",
        "Section change request pending hai because the advisor has not signed.",
        "Enrolment form wapas aa gaya and the portal still shows incomplete.",
        "Do sections clash kar rahe hain and registration will not save a swap.",
        "Roll number nahi mila although the admission fee was confirmed.",
        "Waitlist move nahi ho rahi and the morning section still shows seats.",
    ],
    "Attendance": [
        "Meri attendance galat hai and the shortage warning is blocking the exam form.",
        "Lecture attend kiya but the portal still shows absent.",
        "Medical leave approve hui but attendance was not updated.",
        "Biometric scan ho gaya but the sheet still marks me absent.",
        "Lab attendance sheet par naam nahi hai and the instructor has not uploaded it.",
        "Present mark absent kar diya gaya without any notice.",
    ],
    "Classroom & Laboratory Facilities": [
        "Classroom projector band hai and the lecture slides cannot be shown.",
        "Lab AC cooling nahi kar raha and the practical room is too hot.",
        "Classroom benches hil rahi hain and one stool is broken.",
        "Lab socket spark kar raha hai beside the weighing bench.",
        "Classroom lights flicker karti hain during the afternoon lecture.",
        "Fume hood kaam nahi kar raha and the chemistry practical was stopped.",
    ],
    "Academic & Examination": [
        "Result portal par missing hai and the transcript cannot be requested.",
        "Hall ticket download nahi ho raha before tomorrow's paper.",
        "Marks sheet par galat grade hai and rechecking has no status.",
        "GPA match nahi kar raha between the portal and the printed result.",
        "Internal marks upload nahi hue and the final grade is incomplete.",
        "Seating plan galat room dikha raha hai for the morning examination.",
    ],
}

LOCATIONS = [
    "in the central library",
    "in computer lab 2",
    "in classroom 12",
    "in the biology laboratory",
    "at the accounts counter",
    "in the examination hall",
    "in the girls hostel block B",
    "in the department office",
    "in seminar room 4",
    "in the physics laboratory",
    "at the admission desk",
    "in the civil engineering corridor",
]

TIMES = [
    "since Monday morning",
    "for the last two days",
    "after yesterday's maintenance",
    "during the evening shift",
    "before tomorrow's deadline",
    "since the portal update",
    "for the whole week",
    "after the timetable change",
]

OPENERS = [
    "Please look into this:",
    "I need help because",
    "This is affecting my studies:",
    "Kindly check why",
    "I am reporting that",
    "The issue is that",
    "Students in my batch are stuck because",
    "I have already visited the office, but",
]

CLOSERS = [
    "Please restore normal service.",
    "Kindly correct the record.",
    "I need this resolved before the next class.",
    "Please confirm when this will be fixed.",
    "This is delaying my academic work.",
    "I request an official update.",
]

PAIR_CONNECTORS = [
    "and",
    "and also",
    "while at the same time",
    "plus",
    "and separately",
    "together with the fact that",
]

SPELLING = {
    "wifi": "wify",
    "attendance": "attendence",
    "laboratory": "labratory",
    "examination": "examinaton",
    "registration": "registation",
    "projector": "projecter",
    "receipt": "reciept",
    "portal": "portel",
    "scholarship": "scholarshp",
    "biometric": "biomatric",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _join_categories(categories) -> str:
    ordered = [name for name in CATEGORIES if name in categories]
    return "|".join(ordered)


class DatasetBuilder:
    def __init__(self):
        self.rows = []
        self.seen = set()
        self.next_id = 1

    def add(self, text, categories, language, group_id, source):
        cleaned = _norm(text)
        key = cleaned.lower()
        if not cleaned or key in self.seen:
            return False
        labels = [name for name in CATEGORIES if name in categories]
        if not labels:
            return False
        self.seen.add(key)
        self.rows.append(
            {
                "id": self.next_id,
                "group_id": group_id,
                "text": cleaned,
                "categories": _join_categories(labels),
                "language": language,
                "split": "",
                "source": source,
            }
        )
        self.next_id += 1
        return True


def _english_single(builder: DatasetBuilder):
    for category, issues in ENGLISH_ISSUES.items():
        for index, issue in enumerate(issues):
            group = f"en-single-{category}-{index}"
            location = LOCATIONS[index % len(LOCATIONS)]
            when = TIMES[index % len(TIMES)]
            opener = OPENERS[index % len(OPENERS)]
            closer = CLOSERS[index % len(CLOSERS)]
            variants = [
                f"{issue[0].upper() + issue[1:]} {location}.",
                f"{opener} {issue} {when}. {closer}",
                f"I am writing about {issue}. This happened {when} {location}.",
                f"Can someone check why {issue}? The problem is still open {when}.",
            ]
            if index % 5 == 0:
                variants.append(f"{issue[0].upper() + issue[1:]}.")
            if index % 7 == 0:
                variants.append(
                    f"{opener} {issue} {location}. I already explained this to the department, "
                    f"and the same fault is still present {when}. {closer} "
                    f"The delay is affecting lectures, submissions, and my ability to follow the published timetable."
                )
            for variant in variants:
                builder.add(variant, [category], "english", group, "generated_english")


def _roman_single(builder: DatasetBuilder):
    for category, issues in ROMAN_ISSUES.items():
        for index, issue in enumerate(issues):
            group = f"ur-single-{category}-{index}"
            variants = [
                f"{issue[0].upper() + issue[1:]}.",
                f"Please check, {issue}.",
                f"Shikayat yeh hai ke {issue}.",
                f"{issue[0].upper() + issue[1:]}. Kindly is maslay ko jaldi theek karein.",
            ]
            for variant in variants:
                builder.add(variant, [category], "roman_urdu", group, "generated_roman")


def _mixed_single(builder: DatasetBuilder):
    for category, issues in MIXED_ISSUES.items():
        for index, issue in enumerate(issues):
            group = f"mix-single-{category}-{index}"
            builder.add(issue, [category], "mixed", group, "generated_mixed")
            builder.add(
                f"{issue} Please review this mixed-language complaint.",
                [category],
                "mixed",
                group,
                "generated_mixed",
            )


def _pair_text(left, right, connector, language):
    if language == "roman_urdu":
        return f"{left[0].upper() + left[1:]} aur {right}."
    if language == "mixed":
        return f"{left[0].upper() + left[1:]} and {right}."
    return f"{left[0].upper() + left[1:]} {connector} {right}."


def _combinations(builder: DatasetBuilder):
    pairs = []
    for i, left in enumerate(CATEGORIES):
        for right in CATEGORIES[i + 1 :]:
            pairs.append((left, right))
    for pair_index, (left, right) in enumerate(pairs):
        left_issues = ENGLISH_ISSUES[left]
        right_issues = ENGLISH_ISSUES[right]
        for n in range(18):
            group = f"en-pair-{left}-{right}-{n}"
            connector = PAIR_CONNECTORS[n % len(PAIR_CONNECTORS)]
            text = _pair_text(
                left_issues[n % len(left_issues)],
                right_issues[(n + 3) % len(right_issues)],
                connector,
                "english",
            )
            if n % 4 == 0:
                text = f"{text} Both problems are still unresolved {TIMES[n % len(TIMES)]}."
            builder.add(text, [left, right], "english", group, "generated_pair")
        for n in range(4):
            group = f"ur-pair-{left}-{right}-{n}"
            text = _pair_text(
                ROMAN_ISSUES[left][n % len(ROMAN_ISSUES[left])],
                ROMAN_ISSUES[right][(n + 1) % len(ROMAN_ISSUES[right])],
                "aur",
                "roman_urdu",
            )
            builder.add(text, [left, right], "roman_urdu", group, "generated_pair")
        for n in range(3):
            group = f"mix-pair-{left}-{right}-{n}"
            text = (
                f"{ROMAN_ISSUES[left][n % len(ROMAN_ISSUES[left])]} and "
                f"{ENGLISH_ISSUES[right][(n + 2) % len(ENGLISH_ISSUES[right])]}."
            )
            builder.add(text, [left, right], "mixed", group, "generated_pair")

    triples = [
        ("Technical Support", "Attendance", "Fee & Payment"),
        ("Technical Support", "Classroom & Laboratory Facilities", "Academic & Examination"),
        ("Fee & Payment", "Admissions & Registration", "Academic & Examination"),
        ("Attendance", "Academic & Examination", "Admissions & Registration"),
        ("Classroom & Laboratory Facilities", "Technical Support", "Attendance"),
        ("Fee & Payment", "Attendance", "Classroom & Laboratory Facilities"),
        ("Admissions & Registration", "Technical Support", "Fee & Payment"),
        ("Academic & Examination", "Attendance", "Technical Support"),
        ("Classroom & Laboratory Facilities", "Fee & Payment", "Admissions & Registration"),
        ("Technical Support", "Admissions & Registration", "Academic & Examination"),
        ("Attendance", "Fee & Payment", "Academic & Examination"),
        ("Classroom & Laboratory Facilities", "Academic & Examination", "Attendance"),
    ]
    for triple_index, triple in enumerate(triples):
        for n in range(10):
            group = f"en-triple-{triple_index}-{n}"
            parts = [
                ENGLISH_ISSUES[triple[0]][n % len(ENGLISH_ISSUES[triple[0]])],
                ENGLISH_ISSUES[triple[1]][(n + 2) % len(ENGLISH_ISSUES[triple[1]])],
                ENGLISH_ISSUES[triple[2]][(n + 4) % len(ENGLISH_ISSUES[triple[2]])],
            ]
            text = (
                f"{parts[0][0].upper() + parts[0][1:]}, {parts[1]}, and {parts[2]}."
            )
            builder.add(text, list(triple), "english", group, "generated_triple")
        group = f"ur-triple-{triple_index}"
        text = (
            f"{ROMAN_ISSUES[triple[0]][0]} aur {ROMAN_ISSUES[triple[1]][1]} "
            f"aur {ROMAN_ISSUES[triple[2]][2]}."
        )
        builder.add(text, list(triple), "roman_urdu", group, "generated_triple")
        group = f"mix-triple-{triple_index}"
        text = (
            f"{ROMAN_ISSUES[triple[0]][1]} and {ENGLISH_ISSUES[triple[1]][3]}, "
            f"and {ENGLISH_ISSUES[triple[2]][5]}."
        )
        builder.add(text, list(triple), "mixed", group, "generated_triple")

    quads = [
        (
            "Technical Support",
            "Attendance",
            "Fee & Payment",
            "Academic & Examination",
        ),
        (
            "Technical Support",
            "Classroom & Laboratory Facilities",
            "Attendance",
            "Admissions & Registration",
        ),
        (
            "Fee & Payment",
            "Admissions & Registration",
            "Academic & Examination",
            "Attendance",
        ),
        (
            "Classroom & Laboratory Facilities",
            "Technical Support",
            "Fee & Payment",
            "Academic & Examination",
        ),
        (
            "Admissions & Registration",
            "Attendance",
            "Classroom & Laboratory Facilities",
            "Fee & Payment",
        ),
        (
            "Academic & Examination",
            "Technical Support",
            "Admissions & Registration",
            "Classroom & Laboratory Facilities",
        ),
    ]
    for quad_index, quad in enumerate(quads):
        for n in range(8):
            group = f"en-quad-{quad_index}-{n}"
            parts = [
                ENGLISH_ISSUES[quad[i]][(n + i) % len(ENGLISH_ISSUES[quad[i]])]
                for i in range(4)
            ]
            text = (
                f"{parts[0][0].upper() + parts[0][1:]}; {parts[1]}; "
                f"{parts[2]}; and {parts[3]}."
            )
            builder.add(text, list(quad), "english", group, "generated_quad")
        group = f"mix-quad-{quad_index}"
        text = (
            f"{ROMAN_ISSUES[quad[0]][0]} and {ENGLISH_ISSUES[quad[1]][1]}; "
            f"{ENGLISH_ISSUES[quad[2]][2]}; and {ENGLISH_ISSUES[quad[3]][3]}."
        )
        builder.add(text, list(quad), "mixed", group, "generated_quad")


def _challenges(builder: DatasetBuilder):
    mention_only = [
        (
            "My WiFi is working properly but my attendance is incorrect.",
            ["Attendance"],
            "english",
        ),
        (
            "The classroom projector is working properly, but my semester fee is still pending.",
            ["Fee & Payment"],
            "english",
        ),
        (
            "I already paid the tuition, and now the only remaining problem is that course registration is closed.",
            ["Admissions & Registration"],
            "english",
        ),
        (
            "Attendance is fine this month. The examination result is missing from the portal.",
            ["Academic & Examination"],
            "english",
        ),
        (
            "The laboratory AC was repaired yesterday. My current complaint is that the Wi-Fi is down.",
            ["Technical Support"],
            "english",
        ),
        (
            "Registration is complete. The classroom lights still flicker during lectures.",
            ["Classroom & Laboratory Facilities"],
            "english",
        ),
        (
            "The fee portal is working, but my lecture attendance is marked absent.",
            ["Attendance"],
            "english",
        ),
        (
            "WiFi is restored. The hall ticket still cannot be downloaded.",
            ["Academic & Examination"],
            "english",
        ),
        (
            "Mera wifi theek chal raha hai lekin attendance galat hai.",
            ["Attendance"],
            "roman_urdu",
        ),
        (
            "Fee jama ho chuki hai, masla sirf yeh hai ke registration band hai.",
            ["Admissions & Registration"],
            "roman_urdu",
        ),
        (
            "Projector theek hai but meri semester fee pending hai.",
            ["Fee & Payment"],
            "mixed",
        ),
        (
            "Attendance complete hai, lekin result portal par missing hai.",
            ["Academic & Examination"],
            "mixed",
        ),
    ]
    for index, (text, labels, language) in enumerate(mention_only):
        builder.add(text, labels, language, f"challenge-mention-{index}", "challenge_mention")
        builder.add(
            f"{text} I am not complaining about the part that already works.",
            labels,
            language,
            f"challenge-mention-{index}",
            "challenge_mention",
        )

    negations = [
        ("The Wi-Fi is not working in the library.", ["Technical Support"], "english"),
        ("My attendance is not correct for Monday's lecture.", ["Attendance"], "english"),
        ("The fee receipt is not showing after payment.", ["Fee & Payment"], "english"),
        ("I cannot register for the required laboratory course.", ["Admissions & Registration"], "english"),
        ("The projector is not displaying any image.", ["Classroom & Laboratory Facilities"], "english"),
        ("The examination result is not visible on the portal.", ["Academic & Examination"], "english"),
        ("I am not saying the fee is unpaid; the Wi-Fi is down.", ["Technical Support"], "english"),
        ("The classroom is not the problem. My attendance record is wrong.", ["Attendance"], "english"),
        ("Wifi nahi chal raha library mein.", ["Technical Support"], "roman_urdu"),
        ("Attendance sahi nahi lagi hui.", ["Attendance"], "roman_urdu"),
        ("Fee receipt nahi aa rahi payment ke baad.", ["Fee & Payment"], "roman_urdu"),
        ("Hall ticket download nahi ho raha.", ["Academic & Examination"], "roman_urdu"),
        ("Registration nahi ho rahi and the portal is not saving courses.", ["Admissions & Registration"], "mixed"),
        ("Lab AC cooling nahi kar raha and the room is not usable.", ["Classroom & Laboratory Facilities"], "mixed"),
    ]
    for index, (text, labels, language) in enumerate(negations):
        builder.add(text, labels, language, f"challenge-negation-{index}", "challenge_negation")

    resolved = [
        (
            "The Wi-Fi was down yesterday, but it is working properly now. My attendance is still incorrect.",
            ["Attendance"],
            "english",
        ),
        (
            "The projector was fixed this morning. The remaining issue is that the semester fee is unpaid.",
            ["Fee & Payment"],
            "english",
        ),
        (
            "Registration was restored, but the examination result is still missing.",
            ["Academic & Examination"],
            "english",
        ),
        (
            "The laboratory AC is working now. Course registration is still closed.",
            ["Admissions & Registration"],
            "english",
        ),
        (
            "Wifi theek ho gaya hai, lekin attendance ab bhi galat hai.",
            ["Attendance"],
            "roman_urdu",
        ),
        (
            "Projector fix ho gaya, but fee portal still shows unpaid.",
            ["Fee & Payment"],
            "mixed",
        ),
    ]
    for index, (text, labels, language) in enumerate(resolved):
        builder.add(text, labels, language, f"challenge-resolved-{index}", "challenge_resolved")

    ambiguous = [
        (
            "The portal is not updating after I completed the required step.",
            ["Technical Support", "Admissions & Registration"],
            "english",
        ),
        (
            "The office says the record is pending and I cannot see a confirmation.",
            ["Admissions & Registration", "Academic & Examination"],
            "english",
        ),
        (
            "Something is wrong with my campus account and I cannot continue.",
            ["Technical Support"],
            "english",
        ),
        (
            "The department list does not match what I submitted last week.",
            ["Attendance", "Admissions & Registration"],
            "english",
        ),
        (
            "Portal update nahi hua after I finished the process.",
            ["Technical Support"],
            "mixed",
        ),
        (
            "Record pending hai aur confirmation nahi dikh rahi.",
            ["Admissions & Registration"],
            "roman_urdu",
        ),
    ]
    for index, (text, labels, language) in enumerate(ambiguous):
        builder.add(text, labels, language, f"challenge-ambiguous-{index}", "challenge_ambiguous")

    shorts = [
        ("WiFi down.", ["Technical Support"], "english"),
        ("Fee unpaid.", ["Fee & Payment"], "english"),
        ("Registration closed.", ["Admissions & Registration"], "english"),
        ("Attendance wrong.", ["Attendance"], "english"),
        ("Projector broken.", ["Classroom & Laboratory Facilities"], "english"),
        ("Result missing.", ["Academic & Examination"], "english"),
        ("Wifi band.", ["Technical Support"], "roman_urdu"),
        ("Fee pending.", ["Fee & Payment"], "roman_urdu"),
        ("Hazri galat.", ["Attendance"], "roman_urdu"),
        ("AC kharab.", ["Classroom & Laboratory Facilities"], "roman_urdu"),
        ("Wifi down and attendance wrong.", ["Technical Support", "Attendance"], "english"),
        ("Fee pending aur result missing.", ["Fee & Payment", "Academic & Examination"], "mixed"),
    ]
    for index, (text, labels, language) in enumerate(shorts):
        builder.add(text, labels, language, f"challenge-short-{index}", "challenge_short")

    spelling_rows = []
    for category, issues in ENGLISH_ISSUES.items():
        issue = issues[1]
        mutated = issue
        for src, dst in SPELLING.items():
            mutated = mutated.replace(src, dst)
        if mutated != issue:
            spelling_rows.append((f"{mutated[0].upper() + mutated[1:]}.", [category], "english"))
    spelling_rows.extend(
        [
            ("The attendence sheet is incorect for my section.", ["Attendance"], "english"),
            ("The projecter in classrom 12 is not working.", ["Classroom & Laboratory Facilities"], "english"),
            ("My examinaton result is missng from the portel.", ["Academic & Examination"], "english"),
            ("The registation window is stil closed.", ["Admissions & Registration"], "english"),
            ("The tution reciept is not showing.", ["Fee & Payment"], "english"),
            ("The libary wify is disconected.", ["Technical Support"], "english"),
        ]
    )
    for index, (text, labels, language) in enumerate(spelling_rows):
        builder.add(text, labels, language, f"challenge-spelling-{index}", "challenge_spelling")


def _proposal_rows(builder: DatasetBuilder):
    if not PROPOSAL.exists():
        return
    with PROPOSAL.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            text = _norm(row.get("text") or "")
            category = (row.get("category") or "").strip()
            if category not in CATEGORIES or not text:
                continue
            stem = " ".join(re.findall(r"[A-Za-z]+", text.lower())[:5]) or f"row{index}"
            group = f"proposal-{category}-{stem}"
            builder.add(text, [category], "english", group, "proposal_dataset")


def _assign_splits(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    rng = random.Random(SEED)
    group_ids = list(groups)
    rng.shuffle(group_ids)
    total = len(rows)
    targets = {"train": 0.70 * total, "validation": 0.15 * total, "test": 0.15 * total}
    assigned = {"train": 0, "validation": 0, "test": 0}
    label_counts = {
        split: {category: 0 for category in CATEGORIES} for split in assigned
    }

    def score(split, group_rows):
        size_gap = targets[split] - assigned[split]
        labels = set()
        for row in group_rows:
            labels.update(row["categories"].split("|"))
        rarity = sum(1.0 / (1 + label_counts[split][label]) for label in labels)
        return size_gap + rarity

    for group_id in group_ids:
        group_rows = groups[group_id]
        split = max(assigned, key=lambda name: score(name, group_rows))
        if assigned[split] >= targets[split] and any(
            assigned[other] < targets[other] for other in assigned
        ):
            split = min(assigned, key=lambda name: assigned[name] / max(targets[name], 1))
        for row in group_rows:
            row["split"] = split
            for label in row["categories"].split("|"):
                label_counts[split][label] += 1
        assigned[split] += len(group_rows)


def build_dataset():
    builder = DatasetBuilder()
    _proposal_rows(builder)
    _english_single(builder)
    _roman_single(builder)
    _mixed_single(builder)
    _combinations(builder)
    _challenges(builder)
    _assign_splits(builder.rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "group_id", "text", "categories", "language", "split"],
        )
        writer.writeheader()
        for row in builder.rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    return builder.rows


def main():
    rows = build_dataset()
    print("rows", len(rows))
    print("unique", len({row["text"].lower() for row in rows}))
    splits = defaultdict(int)
    languages = defaultdict(int)
    labels = defaultdict(int)
    combos = defaultdict(int)
    for row in rows:
        splits[row["split"]] += 1
        languages[row["language"]] += 1
        combos[row["categories"].count("|") + 1] += 1
        for label in row["categories"].split("|"):
            labels[label] += 1
    print("splits", dict(splits))
    print("languages", dict(languages))
    print("labels", dict(labels))
    print("cardinality", dict(combos))


if __name__ == "__main__":
    main()
