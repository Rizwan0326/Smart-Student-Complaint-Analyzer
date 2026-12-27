"""Build the synthetic semantic-similarity evaluation file.

The pairs are written examples, not private student complaints.
They need real-world validation before the scores are treated as campus accuracy.
Complaint sentences do not overlap across the validation and test splits.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "semantic_similarity_evaluation.csv"

# Each item is (text_a, text_b, label, pair_type, language, split).
# label is duplicate or not_duplicate.
PAIRS = [
    # Validation: semantic duplicates and paraphrases
    ("Campus WiFi is not working.", "The university wireless network is down.", "duplicate", "semantic_duplicate", "english", "validation"),
    ("I cannot access university internet.", "Students cannot get online through campus internet.", "duplicate", "paraphrase", "english", "validation"),
    ("My attendance is marked absent incorrectly.", "The portal shows me absent even though I attended.", "duplicate", "paraphrase", "english", "validation"),
    ("Meri attendance galat lagi hui hai.", "Attendance portal par meri hazri ghalat absent mark hai.", "duplicate", "paraphrase", "roman_urdu", "validation"),
    ("My classroom AC is not working.", "The lecture room air conditioner has stopped cooling.", "duplicate", "paraphrase", "english", "validation"),
    ("The air conditioner in my lecture room is broken.", "Classroom AC is not cooling the students.", "duplicate", "semantic_duplicate", "english", "validation"),
    ("I cannot pay my semester fee.", "The fee portal will not accept my semester payment.", "duplicate", "paraphrase", "english", "validation"),
    ("Meri fees jama nahi ho rahi.", "Semester fee submit karne mein portal error aa raha hai.", "duplicate", "paraphrase", "roman_urdu", "validation"),
    ("The library wifi is not working.", "University library Wi-Fi is not working.", "duplicate", "semantic_duplicate", "english", "validation"),
    ("There is no internet connection in the library.", "Library internet connection is unavailable.", "duplicate", "paraphrase", "english", "validation"),
    ("Hostel water supply stopped after 9 pm.", "After nine in the evening the hostel has no water.", "duplicate", "paraphrase", "english", "validation"),
    ("Exam hall ticket download nahi ho raha.", "I cannot download my examination hall ticket.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
    ("The projector in classroom 12 shows a blank screen.", "Classroom 12 projector stays blank during lectures.", "duplicate", "paraphrase", "english", "validation"),
    ("Admission form submit kiya tha lekin status pending hai.", "My admission application is still pending after submission.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
    ("The biometric machine rejects my fingerprint.", "Fingerprint attendance device does not accept my finger.", "duplicate", "paraphrase", "english", "validation"),
    ("Campus email password reset link never arrives.", "I never receive the campus email reset message.", "duplicate", "paraphrase", "english", "validation"),
    ("The hostel geyser is not heating water.", "Hostel geyser garam pani nahi de raha.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
    ("Quiz marks on the portal do not match the sheet.", "Portal quiz marks are different from the marked paper.", "duplicate", "paraphrase", "english", "validation"),
    ("The chemistry lab has no distilled water.", "Distilled water is missing in the chemistry laboratory.", "duplicate", "paraphrase", "english", "validation"),
    ("Transport bus is late every morning.", "The morning campus bus keeps arriving late.", "duplicate", "paraphrase", "english", "validation"),
    ("Fee challan paid but portal still unpaid.", "I paid the fee challan and the portal still says unpaid.", "duplicate", "paraphrase", "english", "validation"),
    ("Meri fees jama ho gai hai lekin portal update nahi hua.", "Fee payment is done but the student portal is not updated.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
    ("The classroom fan is making a loud noise.", "Lecture hall fan is noisy and disturbing the class.", "duplicate", "paraphrase", "english", "validation"),
    ("Course registration rejects my selected elective.", "I cannot register the elective I selected.", "duplicate", "paraphrase", "english", "validation"),
    ("Scholarship installment has not been credited.", "This month scholarship amount is not in my account.", "duplicate", "paraphrase", "english", "validation"),
    ("Lab AC kaam nahi kar raha.", "The laboratory air conditioner is not working.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
    ("Printer in the computer lab jams every second page.", "Computer lab printer keeps jamming.", "duplicate", "paraphrase", "english", "validation"),
    ("Midterm seating plan is missing my roll number.", "My roll number is absent from the midterm seating plan.", "duplicate", "paraphrase", "english", "validation"),
    ("The elevator stops between floors.", "Academic block lift gets stuck between floors.", "duplicate", "paraphrase", "english", "validation"),
    ("Canteen meal token machine is out of order.", "The canteen token machine is not working.", "duplicate", "paraphrase", "english", "validation"),
    ("Internship form deadline passed while portal was down.", "The internship portal outage made me miss the deadline.", "duplicate", "paraphrase", "english", "validation"),
    ("Classroom lights flicker and one tube is broken.", "One classroom tube light is broken and the lights flicker.", "duplicate", "paraphrase", "english", "validation"),
    ("Advisor has not approved my course add request.", "My course add request is still waiting for advisor approval.", "duplicate", "paraphrase", "english", "validation"),
    ("Parking sticker issued but gate still blocks my car.", "The parking gate still blocks me after the sticker was issued.", "duplicate", "paraphrase", "english", "validation"),
    ("Seminar hall microphone cuts out.", "The seminar microphone keeps cutting the audio.", "duplicate", "paraphrase", "english", "validation"),
    ("Medical certificate uploaded but leave is unmarked.", "Leave is still unmarked after I uploaded the medical certificate.", "duplicate", "paraphrase", "english", "validation"),
    ("Sports ground lights do not turn on.", "Evening sports lights are not turning on.", "duplicate", "paraphrase", "english", "validation"),
    ("Duplicate ID card request has no status update.", "There is no update on my duplicate identity card request.", "duplicate", "paraphrase", "english", "validation"),
    ("Final year project portal will not accept the PDF.", "The FYP portal rejects my PDF upload.", "duplicate", "paraphrase", "english", "validation"),
    ("Library barcode scanner does not read student cards.", "Student cards are not scanned by the library barcode reader.", "duplicate", "paraphrase", "english", "validation"),
    ("Washroom mein pani nahi aa raha.", "There is no water in the washroom.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
    ("Result card par mera naam ghalat likha hai.", "My name is written incorrectly on the result card.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
    ("Hostel ke kamray mein pankha kharab hai.", "The fan in my hostel room is broken.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
    ("WiFi down in computer lab 2.", "Computer lab 2 has no working WiFi.", "duplicate", "paraphrase", "english", "validation"),
    ("The reading room is too hot to study.", "Students cannot study because the reading room is overheating.", "duplicate", "paraphrase", "english", "validation"),
    ("Online result card shows another student's name.", "The result card online displays a different student's name.", "duplicate", "paraphrase", "english", "validation"),
    ("Transcript request waiting for three weeks.", "I have waited three weeks for the transcript request.", "duplicate", "paraphrase", "english", "validation"),
    ("Department notice board still shows last year timetable.", "Last year's timetable is still on the department notice board.", "duplicate", "paraphrase", "english", "validation"),
    ("Fee refund for dropped course not processed.", "The dropped course fee refund has not been processed.", "duplicate", "paraphrase", "english", "validation"),
    ("Hostel laundry machine leaks water.", "Water is leaking from the hostel laundry machine.", "duplicate", "paraphrase", "english", "validation"),
    # Validation: non-duplicates
    ("My examination result is incorrect.", "The campus internet is unavailable.", "not_duplicate", "unrelated", "english", "validation"),
    ("WiFi is working properly now.", "WiFi has stopped working completely.", "not_duplicate", "contradictory", "english", "validation"),
    ("I cannot pay my semester fee.", "I have paid my fee but the portal is not updated.", "not_duplicate", "same_category_different_problem", "english", "validation"),
    ("The library is closed today.", "The library wifi password was changed.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("Please open the exam hall early.", "The exam result sheet has a typing error.", "not_duplicate", "same_category_different_problem", "english", "validation"),
    ("Hostel mess food quality is poor.", "Hostel WiFi speed is very slow.", "not_duplicate", "same_category_different_problem", "english", "validation"),
    ("I need a classroom change.", "The classroom projector remote is missing.", "not_duplicate", "same_category_different_problem", "english", "validation"),
    ("Admission merit list is delayed.", "The admission office chair is broken.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("Attendance was restored after the appeal.", "Attendance is still marked absent.", "not_duplicate", "contradictory", "english", "validation"),
    ("Fee refund has been credited.", "Fee refund has not arrived.", "not_duplicate", "contradictory", "english", "validation"),
    ("Mera result theek ho gaya hai.", "Mera result abhi bhi ghalat hai.", "not_duplicate", "contradictory", "roman_urdu", "validation"),
    ("Campus WiFi is working now.", "Campus WiFi band hai.", "not_duplicate", "contradictory", "english_roman_urdu", "validation"),
    ("The sports ground lights work now.", "The chemistry lab has no gas supply.", "not_duplicate", "unrelated", "english", "validation"),
    ("I lost my calculator in the cafeteria.", "The scholarship form deadline is tomorrow.", "not_duplicate", "unrelated", "english", "validation"),
    ("Bus route timing changed without notice.", "The library barcode scanner is dusty.", "not_duplicate", "unrelated", "english", "validation"),
    ("Please share the cricket score.", "My hall ticket will not download.", "not_duplicate", "unrelated", "english", "validation"),
    ("The canteen increased tea prices.", "The examination seating plan is missing names.", "not_duplicate", "unrelated", "english", "validation"),
    ("My cousin is visiting next week.", "The hostel geyser is cold.", "not_duplicate", "unrelated", "english", "validation"),
    ("Classroom whiteboard markers are dry.", "The fee challan number is unreadable.", "not_duplicate", "unrelated", "english", "validation"),
    ("I want to join the debate club.", "The biometric attendance machine is offline.", "not_duplicate", "unrelated", "english", "validation"),
    ("The parking lot is full.", "My course registration elective was rejected.", "not_duplicate", "unrelated", "english", "validation"),
    ("Lab coats have not been issued.", "The campus email inbox is full.", "not_duplicate", "unrelated", "english", "validation"),
    ("The seminar started late.", "The seminar microphone is working now.", "not_duplicate", "contradictory", "english", "validation"),
    ("Water supply in hostel is restored.", "Hostel water supply stopped again tonight.", "not_duplicate", "contradictory", "english", "validation"),
    ("AC is cooling the classroom now.", "Classroom AC is still not working.", "not_duplicate", "contradictory", "english", "validation"),
    ("Portal fee status is updated.", "Portal fee status is still unpaid.", "not_duplicate", "contradictory", "english", "validation"),
    ("Library is open and wifi works.", "Library wifi is down and pages will not load.", "not_duplicate", "contradictory", "english", "validation"),
    ("Attendance portal shows me present.", "Attendance portal shows me absent.", "not_duplicate", "contradictory", "english", "validation"),
    ("The same classroom has two different issues: lights and noise.", "The classroom booking calendar is wrong.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("Network cable in the lab is unplugged.", "The social network club meeting is cancelled.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("I need the exam form signed.", "I need the exam hall cleaned.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("Fee structure PDF is outdated.", "Fee payment gateway timed out.", "not_duplicate", "same_category_different_problem", "english", "validation"),
    ("Admission interview date changed.", "Admission portal password reset failed.", "not_duplicate", "same_category_different_problem", "english", "validation"),
    ("Meri class ka timing change ho gaya.", "Meri class ka projector kharab hai.", "not_duplicate", "same_category_different_problem", "roman_urdu", "validation"),
    ("Hostel room lock is broken.", "Hostel mess is serving stale food.", "not_duplicate", "same_category_different_problem", "english", "validation"),
    ("The teacher uploaded notes late.", "The classroom fan is broken.", "not_duplicate", "unrelated", "english", "validation"),
    ("I cannot find my lost ID card.", "The ID card printer in admin office is jammed.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("Weather is hot today.", "The classroom AC is not working.", "not_duplicate", "unrelated", "english", "validation"),
    ("The football match starts at five.", "The sports ground lights failed last night.", "not_duplicate", "unrelated", "english", "validation"),
    ("Please recommend a laptop.", "The computer lab printer is jammed.", "not_duplicate", "unrelated", "english", "validation"),
    ("My phone battery drains quickly.", "Campus email password reset failed.", "not_duplicate", "unrelated", "english", "validation"),
    ("The garden needs watering.", "The laboratory needs distilled water.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("I paid the library fine.", "I cannot pay the semester fee.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("Exam is postponed.", "Exam result is incorrect.", "not_duplicate", "same_category_different_problem", "english", "validation"),
    ("WiFi password was shared in class.", "WiFi hardware in the lab is broken.", "not_duplicate", "similar_words_different_meaning", "english", "validation"),
    ("The bus arrived on time today.", "The bus has been late all week.", "not_duplicate", "contradictory", "english", "validation"),
    ("Scholarship was credited yesterday.", "Scholarship has not been credited this month.", "not_duplicate", "contradictory", "english", "validation"),
    # Test split: held-out unique sentences
    ("Campus WiFi is not working today.", "I cannot access the university internet this morning.", "duplicate", "semantic_duplicate", "english", "test"),
    ("My attendance is marked absent incorrectly for Monday.", "Meri Monday ki attendance galat lagi hui hai.", "duplicate", "cross_lingual", "english_roman_urdu", "test"),
    ("My classroom AC is not working in room 7.", "The air conditioner in lecture room 7 is broken.", "duplicate", "paraphrase", "english", "test"),
    ("The student portal WiFi login page never loads.", "Students cannot open the campus wireless login page.", "duplicate", "paraphrase", "english", "test"),
    ("Hostel water is unavailable after midnight.", "After midnight the hostel taps have no water.", "duplicate", "paraphrase", "english", "test"),
    ("I cannot download the final exam hall ticket.", "Final examination hall ticket download fails.", "duplicate", "paraphrase", "english", "test"),
    ("Mera hall ticket download nahi ho raha.", "The hall ticket file will not download for me.", "duplicate", "cross_lingual", "english_roman_urdu", "test"),
    ("Fee payment succeeded but portal shows unpaid balance.", "The portal still shows unpaid after my fee payment.", "duplicate", "paraphrase", "english", "test"),
    ("Meri fee payment ho chuki hai magar portal unpaid dikhata hai.", "I paid the fee and the portal still shows a balance.", "duplicate", "cross_lingual", "english_roman_urdu", "test"),
    ("The physics lab power socket is dead.", "Physics laboratory power socket is not working.", "duplicate", "paraphrase", "english", "test"),
    ("Library card scan fails at the issue desk.", "The issue desk scanner does not read my library card.", "duplicate", "paraphrase", "english", "test"),
    ("Classroom 4 projector lamp is fused.", "The projector lamp in classroom 4 has burned out.", "duplicate", "paraphrase", "english", "test"),
    ("Admission status has stayed pending for two weeks.", "My admission application is pending since two weeks.", "duplicate", "paraphrase", "english", "test"),
    ("Campus email reset mail never reaches my inbox.", "The password reset email from campus mail does not arrive.", "duplicate", "paraphrase", "english", "test"),
    ("Girls hostel geyser is cold in the morning.", "Morning water from the girls hostel geyser is not hot.", "duplicate", "paraphrase", "english", "test"),
    ("Boys hostel mess serves food late.", "The boys hostel mess is late with meals.", "duplicate", "paraphrase", "english", "test"),
    ("Quiz 2 marks on LMS are lower than the paper.", "LMS quiz 2 marks do not match the marked paper.", "duplicate", "paraphrase", "english", "test"),
    ("The north gate parking reader rejects my sticker.", "North gate parking reader does not accept the issued sticker.", "duplicate", "paraphrase", "english", "test"),
    ("Seminar room 4 microphone has no sound.", "There is no audio from the seminar room 4 microphone.", "duplicate", "paraphrase", "english", "test"),
    ("Medical leave for 12 March is still unmarked.", "My 12 March medical leave has not been marked.", "duplicate", "paraphrase", "english", "test"),
    ("Sports complex lights failed during evening practice.", "Evening practice stopped because sports complex lights failed.", "duplicate", "paraphrase", "english", "test"),
    ("FYP portal rejects the final PDF again.", "I cannot upload the final FYP PDF to the portal.", "duplicate", "paraphrase", "english", "test"),
    ("Washroom on first floor has no water.", "First floor washroom water supply is off.", "duplicate", "paraphrase", "english", "test"),
    ("Result card shows the wrong spelling of my name.", "My name spelling is wrong on the result card.", "duplicate", "paraphrase", "english", "test"),
    ("Computer lab 3 has no internet.", "Internet is unavailable in computer lab 3.", "duplicate", "paraphrase", "english", "test"),
    ("The reading hall is overheating this afternoon.", "This afternoon the reading hall is too hot.", "duplicate", "paraphrase", "english", "test"),
    ("Transcript request has had no update for 20 days.", "No update has appeared on my transcript request in 20 days.", "duplicate", "paraphrase", "english", "test"),
    ("Dropped course refund is still pending.", "The refund for my dropped course is pending.", "duplicate", "paraphrase", "english", "test"),
    ("Laundry machine in hostel block B leaks.", "Hostel block B laundry machine is leaking.", "duplicate", "paraphrase", "english", "test"),
    ("Elective registration page rejects my choice.", "I cannot save the elective choice on the registration page.", "duplicate", "paraphrase", "english", "test"),
    ("Scholarship for April has not reached my account.", "April scholarship amount is missing from my account.", "duplicate", "paraphrase", "english", "test"),
    ("Lab practical stopped because power went out.", "The lab practical ended when the power failed.", "duplicate", "paraphrase", "english", "test"),
    ("Morning campus bus arrived 25 minutes late.", "The campus bus was 25 minutes late this morning.", "duplicate", "paraphrase", "english", "test"),
    ("Fingerprint device at gate 2 rejects my finger.", "Gate 2 fingerprint device does not accept my fingerprint.", "duplicate", "paraphrase", "english", "test"),
    ("Admin block elevator stops between floor 1 and 2.", "The admin block lift is stuck between the first and second floor.", "duplicate", "paraphrase", "english", "test"),
    ("Canteen token machine shows an error.", "The canteen token machine is showing an error and not working.", "duplicate", "paraphrase", "english", "test"),
    ("Internship portal was down on the deadline day.", "I missed the internship deadline because the portal was down.", "duplicate", "paraphrase", "english", "test"),
    ("Tube light in classroom 9 is broken.", "Classroom 9 has a broken tube light.", "duplicate", "paraphrase", "english", "test"),
    ("Advisor approval for course add is still missing.", "My course add request still needs advisor approval.", "duplicate", "paraphrase", "english", "test"),
    ("Notice board timetable is from the previous year.", "The department notice board still has last year's timetable.", "duplicate", "paraphrase", "english", "test"),
    ("Library wifi disconnects every few minutes.", "The library wireless connection drops every few minutes.", "duplicate", "paraphrase", "english", "test"),
    ("Hostel room fan stopped working last night.", "Last night the fan in my hostel room stopped.", "duplicate", "paraphrase", "english", "test"),
    ("Exam timetable lists the wrong room for my paper.", "My paper is listed in the wrong room on the exam timetable.", "duplicate", "paraphrase", "english", "test"),
    ("Online result shows another student's roll number.", "The online result page displays a different roll number.", "duplicate", "paraphrase", "english", "test"),
    ("Chemistry lab distilled water drum is empty.", "There is no distilled water left in the chemistry lab.", "duplicate", "paraphrase", "english", "test"),
    ("Printer in lab 1 jams on every page.", "Lab 1 printer jams whenever I print a page.", "duplicate", "paraphrase", "english", "test"),
    ("Midterm seating chart omitted my roll number.", "My roll number is missing from the midterm seating chart.", "duplicate", "paraphrase", "english", "test"),
    ("Course add request is waiting since Monday.", "Since Monday my course add request has been waiting.", "duplicate", "paraphrase", "english", "test"),
    ("The LMS assignment upload fails after login.", "After I log in, LMS will not upload the assignment.", "duplicate", "paraphrase", "english", "test"),
    ("Girls hostel water motor is not starting.", "The water motor in the girls hostel will not start.", "duplicate", "paraphrase", "english", "test"),
    # Test non-duplicates
    ("My examination result is incorrect this semester.", "The campus internet is unavailable this morning.", "not_duplicate", "unrelated", "english", "test"),
    ("WiFi is working properly now in the library.", "WiFi has stopped working completely in the library.", "not_duplicate", "contradictory", "english", "test"),
    ("I cannot pay my semester fee today.", "I have paid my fee but the portal is not updated today.", "not_duplicate", "same_category_different_problem", "english", "test"),
    ("The library reading room is closed for cleaning.", "The library wifi password was rotated yesterday.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("Please open exam hall B fifteen minutes early.", "The exam result sheet has a typing error in my name.", "not_duplicate", "same_category_different_problem", "english", "test"),
    ("Hostel mess dinner quality was poor yesterday.", "Hostel WiFi speed dropped after 10 pm.", "not_duplicate", "same_category_different_problem", "english", "test"),
    ("I need a classroom change for the morning lecture.", "The classroom projector remote is missing from room 3.", "not_duplicate", "same_category_different_problem", "english", "test"),
    ("Admission merit list for fall is delayed.", "The admission office waiting chair is broken.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("Attendance for Friday was restored after appeal.", "Attendance for Friday is still marked absent.", "not_duplicate", "contradictory", "english", "test"),
    ("Fee refund for the lab course has been credited.", "Fee refund for the lab course has not arrived.", "not_duplicate", "contradictory", "english", "test"),
    ("Mera midterm result theek ho gaya hai.", "Mera midterm result abhi bhi ghalat hai.", "not_duplicate", "contradictory", "roman_urdu", "test"),
    ("Campus WiFi is working now in lab 4.", "Campus WiFi band hai in lab 4.", "not_duplicate", "contradictory", "english_roman_urdu", "test"),
    ("Sports ground lights work now after repair.", "The chemistry lab has no gas supply this week.", "not_duplicate", "unrelated", "english", "test"),
    ("I lost my calculator near the cafeteria counter.", "The scholarship form deadline is tomorrow evening.", "not_duplicate", "unrelated", "english", "test"),
    ("Bus route 3 timing changed without a notice.", "The library barcode scanner glass is dusty.", "not_duplicate", "unrelated", "english", "test"),
    ("Please share yesterday's cricket score.", "My hall ticket PDF will not download.", "not_duplicate", "unrelated", "english", "test"),
    ("The canteen increased the price of tea.", "The examination seating plan is missing several names.", "not_duplicate", "unrelated", "english", "test"),
    ("My cousin is visiting the city next week.", "The hostel geyser water is cold tonight.", "not_duplicate", "unrelated", "english", "test"),
    ("Classroom whiteboard markers dried out again.", "The fee challan number on my receipt is unreadable.", "not_duplicate", "unrelated", "english", "test"),
    ("I want to join the campus debate club.", "The biometric attendance machine at gate 1 is offline.", "not_duplicate", "unrelated", "english", "test"),
    ("The north parking lot is full this morning.", "My course registration elective was rejected again.", "not_duplicate", "unrelated", "english", "test"),
    ("Lab coats for the new batch have not been issued.", "The campus email inbox is full and bouncing mail.", "not_duplicate", "unrelated", "english", "test"),
    ("The evening seminar started twenty minutes late.", "The hall microphone is working after the repair.", "not_duplicate", "contradictory", "english", "test"),
    ("Water supply in hostel block C is restored.", "Hostel block C water supply stopped again tonight.", "not_duplicate", "contradictory", "english", "test"),
    ("AC is cooling classroom 5 now.", "Classroom 5 AC is still not working.", "not_duplicate", "contradictory", "english", "test"),
    ("Portal fee status is updated for my challan.", "Portal fee status is still unpaid for my challan.", "not_duplicate", "contradictory", "english", "test"),
    ("Library is open and the wifi works tonight.", "Library wifi is down and journal pages will not load.", "not_duplicate", "contradictory", "english", "test"),
    ("Attendance portal shows me present for Tuesday.", "Attendance portal shows me absent for Tuesday.", "not_duplicate", "contradictory", "english", "test"),
    ("Classroom 8 has both a lighting fault and noise.", "The classroom booking calendar for room 8 is wrong.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("The network cable behind lab bench 2 is unplugged.", "The social network club meeting is cancelled today.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("I need the exam form signed by the coordinator.", "I need the exam hall floor cleaned before the paper.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("The fee structure PDF on the website is outdated.", "The fee payment gateway timed out twice.", "not_duplicate", "same_category_different_problem", "english", "test"),
    ("Admission interview date was moved to Friday.", "Admission portal password reset failed this morning.", "not_duplicate", "same_category_different_problem", "english", "test"),
    ("Meri subah wali class ka timing change ho gaya.", "Meri subah wali class ka projector kharab hai.", "not_duplicate", "same_category_different_problem", "roman_urdu", "test"),
    ("Hostel room 14 lock is broken.", "Hostel mess is serving stale dinner.", "not_duplicate", "same_category_different_problem", "english", "test"),
    ("The teacher uploaded lecture notes late.", "The classroom ceiling fan is broken.", "not_duplicate", "unrelated", "english", "test"),
    ("I cannot find my lost student ID card.", "The ID card printer in the admin office is jammed.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("The weather is hot in the city today.", "The classroom AC on the second floor is not working.", "not_duplicate", "unrelated", "english", "test"),
    ("The football match starts at five in the evening.", "The sports ground lights failed during last night's practice.", "not_duplicate", "unrelated", "english", "test"),
    ("Please recommend a laptop for programming.", "The computer lab printer is jammed again.", "not_duplicate", "unrelated", "english", "test"),
    ("My phone battery drains quickly after the update.", "Campus email password reset failed twice.", "not_duplicate", "unrelated", "english", "test"),
    ("The campus garden needs watering every evening.", "The biology laboratory needs distilled water.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("I paid the overdue library fine yesterday.", "I cannot pay the semester fee on the portal.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("The morning exam is postponed to next week.", "The morning exam result is incorrect.", "not_duplicate", "same_category_different_problem", "english", "test"),
    ("The WiFi password was shared in the lecture.", "The WiFi hardware in lab 5 is broken.", "not_duplicate", "similar_words_different_meaning", "english", "test"),
    ("The route 2 bus arrived on time today.", "The route 2 bus has been late all week.", "not_duplicate", "contradictory", "english", "test"),
    ("Scholarship was credited to my account yesterday.", "This month the scholarship amount is still missing.", "not_duplicate", "contradictory", "english", "test"),
    ("The projector in hall A is working now.", "Hall A projector still shows a blank screen.", "not_duplicate", "contradictory", "english", "test"),
    ("I already received my duplicate ID card.", "My duplicate ID card request has no status update.", "not_duplicate", "contradictory", "english", "test"),
    ("The LMS is available and assignments upload.", "The LMS assignment upload fails after login today.", "not_duplicate", "contradictory", "english", "test"),
    ("The civil lab drawing sheets were not issued.", "Civil lab drawing sheets are still missing.", "duplicate", "paraphrase", "english", "test"),
    ("Accounts office token display is blank.", "The accounts office token screen is not showing numbers.", "duplicate", "paraphrase", "english", "test"),
    ("The accounts office token display is blank.", "The sports club needs a new football.", "not_duplicate", "unrelated", "english", "test"),
    ("Meri scholarship ki رقم abhi tak nahi aayi.", "My scholarship amount has still not arrived.", "duplicate", "cross_lingual", "english_roman_urdu", "validation"),
]


def _texts(rows):
    values = []
    for row in rows:
        values.extend([row[0].strip().lower(), row[1].strip().lower()])
    return values


def main():
    if len(PAIRS) < 200:
        raise SystemExit(f"need at least 200 pairs, found {len(PAIRS)}")
    validation = [row for row in PAIRS if row[5] == "validation"]
    test = [row for row in PAIRS if row[5] == "test"]
    overlap = set(_texts(validation)) & set(_texts(test))
    if overlap:
        raise SystemExit(f"split texts overlap: {sorted(overlap)[:5]}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["text_a", "text_b", "label", "pair_type", "language", "split"],
        )
        writer.writeheader()
        for text_a, text_b, label, pair_type, language, split in PAIRS:
            writer.writerow(
                {
                    "text_a": text_a,
                    "text_b": text_b,
                    "label": label,
                    "pair_type": pair_type,
                    "language": language,
                    "split": split,
                }
            )
    print(f"wrote {len(PAIRS)} pairs to {OUTPUT}")
    print("validation", len(validation), "test", len(test))


if __name__ == "__main__":
    main()
