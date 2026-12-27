"""Build the synthetic spam-detection dataset.

The rows are generated examples, not private student complaints.
They need real-world validation before the scores are treated as campus accuracy.
"""

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "spam_detection_dataset.csv"
SEED = 42

LOCATIONS = [
    "central library",
    "computer lab 2",
    "girls hostel block B",
    "boys hostel mess",
    "examination hall",
    "accounts office",
    "civil engineering corridor",
    "first floor classroom 12",
    "sports complex",
    "admin block reception",
    "physics laboratory",
    "transport bay",
    "cafeteria annex",
    "seminar room 4",
    "electrical workshop",
    "admission desk",
    "faculty lounge",
    "north parking gate",
]

TIMES = [
    "since Monday morning",
    "for the last two days",
    "after yesterday's rain",
    "during the evening shift",
    "before the midterm",
    "since the semester started",
    "for almost a week",
    "after the maintenance visit",
    "during peak hours",
    "since Friday afternoon",
]

IMPACTS = [
    "students cannot submit the assignment",
    "the lecture had to stop",
    "several classmates missed the quiz",
    "the lab practical was delayed",
    "we cannot download the hall ticket",
    "the reading room is too hot to study",
    "attendance was marked incorrectly",
    "the fee receipt is still missing",
]

GENUINE_ISSUES = [
    "The Wi-Fi keeps disconnecting and the LMS page will not load",
    "My attendance is marked absent even though I attended the lecture",
    "The fee challan was paid but the portal still shows unpaid",
    "The exam timetable lists the wrong room for my paper",
    "The classroom projector shows a blank screen during lectures",
    "The admission form was submitted but my application is still pending",
    "The laboratory AC is not cooling and the room is overheating",
    "The hostel water supply stopped after 9 pm",
    "The course registration page rejects my selected elective",
    "The library barcode scanner does not read student cards",
    "The scholarship installment has not been credited this month",
    "The quiz marks on the portal do not match the marked sheet",
    "The ceiling fan in the lecture hall is making a loud noise",
    "The transcript request has been waiting for three weeks",
    "The campus email password reset link never arrives",
    "The biometric attendance machine rejects my fingerprint",
    "The bus route timing changed without a notice",
    "The chemistry lab has no distilled water for the practical",
    "The online result card shows another student's name",
    "The classroom whiteboard markers are dried out every morning",
    "The hostel geyser is not heating water",
    "The department notice board still shows last year's timetable",
    "The printer in the computer lab jams on every second page",
    "The fee refund for the dropped course has not been processed",
    "The midterm seating plan is missing my roll number",
    "The elevator in the academic block stops between floors",
    "The canteen meal token machine is out of order",
    "The internship form deadline passed while the portal was down",
    "The classroom lights flicker and one tube is broken",
    "The hostel laundry machine leaks water onto the floor",
    "The advisor has not approved my course add request",
    "The parking sticker was issued but the gate still blocks my car",
    "The microphone in the seminar hall cuts out during presentations",
    "The medical certificate was uploaded but leave is still unmarked",
    "The sports ground lights do not turn on for evening practice",
    "The duplicate ID card request has no status update",
    "The air vent in the drawing hall blows dust onto the desks",
    "The final year project portal will not accept the PDF upload",
]

ROMAN_URDU_GENUINE = [
    "Meri fees jama ho chuki hai lekin portal unpaid dikha raha hai",
    "Library ka wifi do din se band hai aur assignment upload nahi ho rahi",
    "Attendance portal par meri hazri ghalat absent mark ho gayi hai",
    "Hostel ke kamray mein pankha kharab hai aur raat ko garmi bohat hai",
    "Exam hall ticket download nahi ho raha aur paper kal hai",
    "Classroom ka projector lecture ke dauran band ho jata hai",
    "Admission form submit kiya tha lekin status abhi pending hai",
    "Lab ka AC kaam nahi kar raha aur practical mushkil ho gaya hai",
    "Mera scholarship amount is mahine account mein nahi aaya",
    "Campus email ka password reset link receive nahi ho raha",
    "Transport bus subah late aati hai aur class miss ho jati hai",
    "Fee refund ki application di thi lekin koi jawab nahi aaya",
    "Washroom mein pani nahi aa raha aur صفائی bhi theek nahi",
    "Result card par mera naam ghalat likha hua hai",
    "Course registration mein elective select nahi ho raha",
    "Hostel geyser garam pani nahi de raha",
    "Biometric machine meri ungli accept nahi karti",
    "Seminar hall ka mic awaaz cut kar raha hai",
    "Library card scan nahi ho raha aur book issue nahi ho rahi",
    "Midterm seating plan mein mera roll number missing hai",
]

SPELLING_GENUINE = [
    "The libary wifi is not workng and I cant open the lms",
    "My attendence is incorectly marked absnt for tuesday",
    "Fee reciept uploaded but portal stil shows unpaid",
    "Clasroom AC is not workin and the room is very hot",
    "Exam time table has the rong room number",
    "Admision form submited but aplication still pending",
    "Hostal water suplly stops every night",
    "Projektor in room 12 shows a blanck screen",
]

SHORT_GENUINE = [
    "Wifi down",
    "Wi-Fi down",
    "WiFi is down",
    "Internet is down",
    "Network down in lab",
    "Campus wifi down",
    "Internet down in lab",
    "AC not working",
    "Classroom AC broken",
    "Attendance wrong",
    "Attendance marked wrong",
    "Fee unpaid error",
    "Portal crashed",
    "No water hostel",
    "Projector blank",
    "Exam room wrong",
    "Lab power out",
    "Card not scanning",
    "Bus late again",
    "Marks missing",
    "Fan broken",
    "Login failed",
    "Hall ticket missing",
    "Class too hot",
    "Hostel geyser cold",
    "Library scanner broken",
    "Fee portal error",
    "Exam form missing",
    "Lab lights off",
    "No internet hostel",
    "Quiz marks wrong",
    "ID card not issued",
    "Classroom fan stopped",
]

SPAM_SHORT_PROMOS = [
    "Buy now and get 80 percent discount",
    "Buy now and save 70 percent today",
    "Get 90 percent off this weekend only",
    "Limited discount buy now and claim the offer",
    "Click now for a free gift and huge discount",
    "Order today and get 60 percent discount",
    "Special sale buy now before the offer ends",
    "Win a cash prize buy now and share this deal",
    "Cheap phones on sale buy now with free delivery",
    "Subscribe now and get 50 percent discount",
]

SPAM_PROMOS = [
    "Buy now and get 90 percent discount on branded shoes",
    "Limited offer click this link to win a free smartphone",
    "Earn money from home with this simple online trick",
    "Congratulations you have been selected for a cash prize",
    "Cheap laptops sale today only visit our shop website",
    "Hot deal subscribe now for unlimited movie downloads",
    "Make 5000 rupees daily without any investment",
    "Free recharge offer share this message with ten friends",
    "Luxury watches at half price order before midnight",
    "Work from home job hiring immediately apply on this link",
    "Discount coupon for pizza delivery use code SAVEBIG",
    "Crypto investment plan guaranteed profit every week",
    "Weight loss pills available cash on delivery",
    "Follow this page for free Instagram followers",
    "Exclusive casino bonus claim your reward now",
]

SPAM_REPEAT = [
    "please please please please please please please",
    "hello hello hello hello hello hello hello",
    "test test test test test test test test",
    "ok ok ok ok ok ok ok ok ok ok",
    "spam spam spam spam spam spam spam",
    "click click click click click click",
    "free free free free free free free",
    "win win win win win win win win",
]

MEANINGLESS = [
    "asdfgh qwerty zxcvbn random keys",
    "bbbbbbbbbbbbbbbbbbbb",
    "zzzzzzzzzzzzzzzz",
    "qweqweqwe qweqwe qweqwe",
    "lkjhgfdsa mnbvcxz poiuyt",
    "!!!!????!!!!????",
    "123123123 123123 123",
    "blah blah blah blah blah",
    "xxxxx yyyyy zzzzz",
    "........,,,,,,,",
    "hjklhjkl hjklhjkl",
    "ncncncnc ncncncnc",
    "00000000000000",
    "abcabcabc abcabc",
    "mmm mmm mmm mmm mmm",
    "tyutyutyu tyutyu",
    ";;;;::::;;;;",
    "qwqwqwqw qwqwqw",
    "pppppppppppp",
    "lol lol lol lol lol lol",
]

IRRELEVANT = [
    "What is the weather forecast for Lahore tomorrow",
    "Please recommend a good biryani restaurant near the mall",
    "Who won the cricket match last night",
    "I want to sell my old bicycle this weekend",
    "Can you tell me a joke about cats",
    "The movie starts at eight and I already booked seats",
    "My cousin is visiting from another city next month",
    "How do I bake a chocolate cake at home",
    "The football team needs a new goalkeeper",
    "I lost my house keys in the park yesterday",
    "Please share the lyrics of that popular song",
    "What time does the shopping mall close today",
    "I am planning a birthday party for my brother",
    "The neighbour's dog keeps barking at night",
    "Can you translate this sentence into French",
    "I need a recipe for chicken karahi",
    "The train to Karachi leaves at dawn",
    "My phone wallpaper looks blurry after the update",
    "Which laptop is best for video editing",
    "The garden plants need watering every evening",
]


def _unique_add(rows, seen, text, label):
    cleaned = " ".join((text or "").split())
    key = cleaned.lower()
    if not cleaned or key in seen:
        return False
    seen.add(key)
    rows.append({"text": cleaned, "label": label})
    return True


def build_rows():
    rng = random.Random(SEED)
    rows = []
    seen = set()

    for issue in GENUINE_ISSUES:
        for location in LOCATIONS:
            time_phrase = TIMES[(len(issue) + len(location)) % len(TIMES)]
            impact = IMPACTS[(len(location) + len(time_phrase)) % len(IMPACTS)]
            text = f"{issue} in the {location} {time_phrase}. As a result, {impact}."
            _unique_add(rows, seen, text, "genuine")
            if sum(1 for row in rows if row["label"] == "genuine") >= 280:
                break
        if sum(1 for row in rows if row["label"] == "genuine") >= 280:
            break

    for issue in ROMAN_URDU_GENUINE:
        _unique_add(rows, seen, issue, "genuine")
        _unique_add(rows, seen, f"{issue}. Please check this.", "genuine")

    for index, issue in enumerate(ROMAN_URDU_GENUINE):
        location = LOCATIONS[index % len(LOCATIONS)]
        text = f"{issue}. Yeh masla {location} mein {TIMES[index % len(TIMES)]} se hai."
        _unique_add(rows, seen, text, "genuine")

    for issue in SPELLING_GENUINE:
        _unique_add(rows, seen, issue, "genuine")

    for index, issue in enumerate(SPELLING_GENUINE):
        text = f"{issue}. This started {TIMES[index % len(TIMES)]} near the {LOCATIONS[index % len(LOCATIONS)]}."
        _unique_add(rows, seen, text, "genuine")

    for issue in SHORT_GENUINE:
        _unique_add(rows, seen, issue, "genuine")

    for index, issue in enumerate(SHORT_GENUINE):
        text = f"{issue} at {LOCATIONS[index % len(LOCATIONS)]}"
        _unique_add(rows, seen, text, "genuine")

    standalone_genuine = [
        "My attendance was marked absent even though I sat in the lecture.",
        "The classroom air conditioner is not cooling the room.",
        "There is smoke coming from a socket in the laboratory.",
        "An electrical spark appeared near the lab switchboard.",
        "The fee has been paid but the student portal still shows a balance.",
        "I cannot download my hall ticket because the exam portal is down.",
        "The hostel water supply has been off since last night.",
        "My course registration page rejects the selected elective.",
        "The library computer cannot open the assignment portal.",
        "The biometric machine does not accept my fingerprint today.",
        "Please correct my attendance for Tuesday morning.",
        "The projector in the lecture hall stays blank.",
        "Our lab practical stopped because the power went out.",
        "The scholarship amount has not reached my account.",
        "The admission application is still pending after submission.",
        "The classroom is too hot because the AC is off.",
        "WiFi in the computer lab keeps dropping.",
        "The exam seating plan does not include my roll number.",
        "The fee challan receipt is uploaded but status is unpaid.",
        "There is a burning smell from the laboratory wiring.",
    ]
    for issue in standalone_genuine:
        _unique_add(rows, seen, issue, "genuine")

    # Extra unique genuine variants with a different impact clause.
    extra_genuine = 0
    for issue in GENUINE_ISSUES:
        for impact in IMPACTS:
            location = LOCATIONS[(extra_genuine + 3) % len(LOCATIONS)]
            text = f"{issue}. This is happening at the {location}, and {impact}."
            if _unique_add(rows, seen, text, "genuine"):
                extra_genuine += 1
            if sum(1 for row in rows if row["label"] == "genuine") >= 320:
                break
        if sum(1 for row in rows if row["label"] == "genuine") >= 320:
            break

    for promo in SPAM_SHORT_PROMOS:
        _unique_add(rows, seen, promo, "spam")
        _unique_add(rows, seen, f"{promo}. Share this offer.", "spam")

    for promo in SPAM_PROMOS:
        _unique_add(rows, seen, promo, "spam")
        _unique_add(rows, seen, f"{promo} Limited time only.", "spam")

    spam_count = 0
    for promo in SPAM_PROMOS:
        for index, location in enumerate(LOCATIONS):
            text = f"{promo}. Offer valid near {location} gate {index + 3}."
            if _unique_add(rows, seen, text, "spam"):
                spam_count += 1
            if spam_count >= 160:
                break
        if spam_count >= 160:
            break

    for phrase in SPAM_REPEAT:
        for index in range(12):
            text = f"{phrase} message {index + 1} please forward this to everyone"
            _unique_add(rows, seen, text, "spam")

    for index in range(80):
        promo = SPAM_PROMOS[index % len(SPAM_PROMOS)]
        text = f"{promo} Reference code SP{1000 + index} expires tonight."
        _unique_add(rows, seen, text, "spam")

    for phrase in MEANINGLESS:
        _unique_add(rows, seen, phrase, "meaningless")
        _unique_add(rows, seen, f"{phrase} {phrase[:6]}", "meaningless")

    meaningless_count = 0
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for index in range(260):
        rng.seed(SEED + index)
        chunk = "".join(rng.choice(alphabet) for _ in range(8 + (index % 9)))
        repeat = alphabet[index % 26] * (12 + (index % 10))
        style = index % 4
        if style == 0:
            text = f"{chunk} {repeat} {chunk[::-1]}"
        elif style == 1:
            text = f"{repeat} {chunk} {index}{index}{index}"
        elif style == 2:
            text = MEANINGLESS[index % len(MEANINGLESS)] + f" {chunk}"
        else:
            text = f"{chunk} !!! {repeat[:10]} ??? {chunk[:5]}"
        if _unique_add(rows, seen, text, "meaningless"):
            meaningless_count += 1
        if meaningless_count >= 250:
            break

    for base in IRRELEVANT:
        _unique_add(rows, seen, base, "irrelevant")

    irrelevant_count = 0
    for base in IRRELEVANT:
        for index, location in enumerate(LOCATIONS):
            text = f"{base}. This is not about campus services at {location}."
            if _unique_add(rows, seen, text, "irrelevant"):
                irrelevant_count += 1
            if irrelevant_count >= 250:
                break
        if irrelevant_count >= 250:
            break

    rng.shuffle(rows)
    return rows


def main():
    rows = build_rows()
    labels = {}
    for row in rows:
        labels[row["label"]] = labels.get(row["label"], 0) + 1
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUTPUT}")
    for label in ("genuine", "spam", "meaningless", "irrelevant"):
        print(label, labels.get(label, 0))
    if len(rows) < 1000:
        raise SystemExit("dataset has fewer than 1000 unique rows")
    if len({row["text"].lower() for row in rows}) != len(rows):
        raise SystemExit("dataset contains duplicate text")


if __name__ == "__main__":
    main()
