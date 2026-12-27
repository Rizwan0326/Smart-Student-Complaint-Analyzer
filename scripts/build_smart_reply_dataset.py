"""Build the synthetic smart-reply intent dataset.

The rows are generated campus examples, not private student records and not
historical staff replies. Related wordings share a group_id so they stay in
the same split.
"""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from pathlib import Path

from ml.prediction import CATEGORY_DEPARTMENT_MAP

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "smart_reply_dataset.csv"
SEED = 42
CATEGORIES = list(CATEGORY_DEPARTMENT_MAP.keys())
INTENTS = [
    "Request Payment Reference",
    "Request Attendance Details",
    "Request Course Information",
    "Request Examination Details",
    "Request Technical Error Details",
    "Request Device Information",
    "Request Classroom Location",
    "Request Registration Details",
    "Request Supporting Documents",
    "Request Additional Information",
    "Acknowledge Complaint",
    "Urgent Human Review",
    "Multiple Issues Review",
]

# Each family is one next-action, not a category label. Several families share
# a complaint category so the model cannot succeed by repeating classification.
FAMILIES = [
    {
        "intent": "Request Payment Reference",
        "category": "Fee & Payment",
        "english": [
            "I have paid my semester fee but the portal still shows unpaid.",
            "The tuition challan was deposited and the fee page is still pending.",
            "Bank transfer for hostel dues is done but accounts still mark it unpaid.",
            "I paid the examination fee and no receipt number is visible on the portal.",
            "The scholarship adjustment is missing after I submitted the paid voucher.",
            "My duplicate fee payment is not showing any transaction reference.",
            "The late fee was added even though the challan was paid on time.",
            "Fee portal still says outstanding after the online payment confirmation.",
        ],
        "roman": [
            "Meri fees jama ho gai hai lekin portal update nahi hua.",
            "Maine challan jama kar diya hai magar fee page unpaid dikha raha hai.",
            "Hostel dues bank se transfer ho gaye hain lekin receipt nahi aa rahi.",
            "Exam fee pay ho chuki hai aur portal par koi reference nahi hai.",
            "Scholarship ke baad bhi fee unpaid show ho rahi hai.",
            "Duplicate payment ho gayi hai aur transaction number nahi mil raha.",
        ],
        "mixed": [
            "Fee pay ho gayi hai but portal still shows unpaid.",
            "Maine semester fee jama ki hai and the receipt is missing.",
            "Bank transfer complete hai lekin accounts unpaid mark kar rahe hain.",
            "Paid challan upload kiya hai but no payment reference dikh raha.",
        ],
    },
    {
        "intent": "Request Attendance Details",
        "category": "Attendance",
        "english": [
            "My attendance is marked absent incorrectly.",
            "I attended yesterday's lecture but the sheet shows absent.",
            "The biometric device marked me absent while I was in class.",
            "Attendance percentage dropped after a class I did not miss.",
            "The teacher marked the whole row absent including students who were present.",
            "My lab attendance is missing for a session I completed.",
            "The portal shows absent for a lecture that was cancelled.",
            "Attendance was updated late and now shows the wrong status.",
            "Please correct the absent mark for the morning lecture I attended.",
            "The attendance register shows me absent even though I signed the sheet.",
            "My weekly attendance total is lower than the classes I actually joined.",
            "The practical attendance was not recorded after I completed the lab.",
        ],
        "roman": [
            "Meri attendance galat lagi hui hai.",
            "Main class mein tha lekin absent mark ho gaya.",
            "Biometric ne mujhe absent dikhaya jab ke main lecture mein tha.",
            "Kal ki attendance missing hai aur percentage gir gayi hai.",
            "Lab session complete kiya tha magar attendance nahi lagi.",
            "Cancelled lecture ki attendance absent show ho rahi hai.",
            "Morning lecture attend kiya tha magar absent mark hai.",
            "Attendance register par sign ke bawajood absent likha hai.",
            "Weekly attendance un classes se kam hai jo maine join ki thin.",
            "Practical complete karne ke baad lab attendance record nahi hui.",
        ],
        "mixed": [
            "Attendance galat lagi hai and the portal shows absent.",
            "Main lecture mein present tha but sheet absent dikha rahi hai.",
            "Biometric attendance wrong hai for yesterday's class.",
            "Lab attendance missing hai even though I completed the practical.",
            "Morning lecture attend kiya but absent mark hai.",
            "Attendance register signed hai even though it shows absent.",
        ],
    },
    {
        "intent": "Request Course Information",
        "category": "Academic & Examination",
        "english": [
            "I need the course outline and credit hours for this subject.",
            "Which instructor is teaching the elective this semester?",
            "Please tell me the prerequisite for the advanced programming course.",
            "The timetable does not show the room or teacher for this course.",
            "I want to know whether this course is offered in the evening section.",
            "The course code on the portal does not match the registered subject.",
            "Please share the assessment breakdown for the current course.",
            "I cannot find the office hours for the course instructor.",
        ],
        "roman": [
            "Is course ka outline aur credit hours chahiye.",
            "Is semester elective kaun sa teacher padha raha hai?",
            "Advanced programming ka prerequisite kya hai?",
            "Timetable mein is course ka room aur teacher nahi dikh raha.",
            "Kya yeh course evening section mein offer ho raha hai?",
            "Portal par course code registered subject se match nahi kar raha.",
        ],
        "mixed": [
            "Course outline chahiye and the credit hours are missing.",
            "Elective teacher kaun hai this semester?",
            "Prerequisite clear nahi hai for this advanced course.",
            "Timetable mein course room missing hai and teacher name bhi nahi hai.",
        ],
    },
    {
        "intent": "Request Examination Details",
        "category": "Academic & Examination",
        "english": [
            "My final examination result is missing.",
            "The midterm marks are not published on the portal.",
            "I cannot download the hall ticket for the upcoming exam.",
            "The revaluation result has not been updated on the grade sheet.",
            "My seating plan for the final paper is not available.",
            "The exam date on the notice does not match the portal.",
            "Internal marks are missing from the transcript preview.",
            "The result website shows an error instead of my grade.",
        ],
        "roman": [
            "Mera final exam result missing hai.",
            "Midterm marks portal par nahi aa rahe.",
            "Hall ticket download nahi ho raha.",
            "Revaluation ka result grade sheet par update nahi hua.",
            "Final paper ka seating plan nahi mil raha.",
            "Notice aur portal par exam date alag hai.",
        ],
        "mixed": [
            "Final result missing hai on the examination portal.",
            "Hall ticket download nahi ho raha before the exam.",
            "Revaluation result update nahi hua on the grade sheet.",
            "Midterm marks portal par nahi hain and I need the details.",
        ],
    },
    {
        "intent": "Request Technical Error Details",
        "category": "Technical Support",
        "english": [
            "I cannot connect to university WiFi.",
            "The student portal login page returns a server error.",
            "The LMS assignment upload fails after I click submit.",
            "University email will not load attachments this morning.",
            "The password reset page stays on a blank screen.",
            "The campus app crashes when I open the timetable.",
            "The results website shows a certificate warning and will not log in.",
            "The online lecture stream buffers and then disconnects.",
        ],
        "roman": [
            "University WiFi connect nahi ho rahi.",
            "Student portal login par server error aa raha hai.",
            "LMS par assignment submit nahi ho rahi.",
            "University email attachments load nahi kar rahi.",
            "Password reset page blank reh jati hai.",
            "Campus app timetable kholte hi crash ho jati hai.",
        ],
        "mixed": [
            "WiFi connect nahi ho rahi and the login page fails.",
            "Portal par server error aa raha hai when I sign in.",
            "LMS upload fail ho raha hai after submit.",
            "Campus app crash ho jati hai when I open the timetable.",
        ],
    },
    {
        "intent": "Request Device Information",
        "category": "Technical Support",
        "english": [
            "The lab computer will not start.",
            "The classroom projector has no display.",
            "The library printer is not responding.",
            "The biometric attendance device is offline.",
            "The smart board in the seminar room will not turn on.",
            "The shared computer in the reading room cannot print.",
            "The laboratory PC freezes after login.",
            "The hostel LAN socket has no link light.",
        ],
        "roman": [
            "Lab ka computer start nahi ho raha.",
            "Classroom projector par display nahi aa raha.",
            "Library printer respond nahi kar raha.",
            "Biometric attendance device offline hai.",
            "Seminar room ka smart board on nahi ho raha.",
            "Reading room ka computer print nahi kar raha.",
        ],
        "mixed": [
            "Lab computer start nahi ho raha and the screen stays black.",
            "Projector display nahi de raha in the classroom.",
            "Library printer offline hai and jobs are stuck.",
            "Biometric device kaam nahi kar raha at the lab entrance.",
        ],
    },
    {
        "intent": "Request Classroom Location",
        "category": "Classroom & Laboratory Facilities",
        "english": [
            "The classroom projector is not working.",
            "The air conditioner in the lecture hall is not cooling.",
            "The laboratory benches have no power sockets.",
            "The classroom lights keep flickering during lectures.",
            "The fan in the tutorial room is broken.",
            "The whiteboard in the seminar hall cannot be cleaned.",
            "The lab stools are damaged and unsafe to sit on.",
            "The classroom door lock is jammed.",
            "Please send someone to the lecture room because the projector lamp is dead.",
            "Room facilities need repair and I can share the classroom number.",
            "The teaching room has a broken desk and a faulty ceiling fan.",
            "The laboratory needs facilities support for the benches and lighting.",
        ],
        "roman": [
            "Classroom ka projector kaam nahi kar raha.",
            "Lecture hall ka AC cooling nahi kar raha.",
            "Lab benches par power sockets nahi hain.",
            "Classroom ki lights lecture ke dauran flicker kar rahi hain.",
            "Tutorial room ka fan kharab hai.",
            "Seminar hall ka whiteboard saaf nahi ho raha.",
            "Lecture room ki facilities theek nahi hain, room number bata sakta hoon.",
            "Classroom mein desk toota hua hai aur fan kharab hai.",
            "Lab ki lighting aur benches repair chahiye.",
            "Teaching room ka projector lamp dead hai.",
        ],
        "mixed": [
            "Classroom projector not working hai and slides cannot be shown.",
            "Lecture hall AC cooling nahi kar raha during class.",
            "Lab benches par sockets nahi hain for the practical.",
            "Tutorial room fan kharab hai and the room is too hot.",
            "Lecture room facilities repair chahiye and I can share the room number.",
            "Classroom desk toota hai and the ceiling fan is faulty.",
        ],
    },
    {
        "intent": "Request Registration Details",
        "category": "Admissions & Registration",
        "english": [
            "My course registration is not showing on the portal.",
            "I cannot add the required elective before the deadline window.",
            "The section change request is still pending.",
            "My enrollment status shows inactive after fee submission.",
            "The registered credit hours do not match my selected courses.",
            "I was dropped from a course I registered for.",
            "The add-drop form is not available on my student account.",
            "My registration slip is missing the current semester courses.",
            "Please review my enrollment because the registered section is blank.",
            "The registration office has not confirmed my selected courses.",
            "I need my current registration details checked before classes continue.",
            "The portal does not list the courses I enrolled in this semester.",
        ],
        "roman": [
            "Meri course registration portal par nahi dikh rahi.",
            "Required elective add nahi ho raha.",
            "Section change request abhi pending hai.",
            "Fee jama karne ke baad enrollment inactive dikh raha hai.",
            "Registered credit hours selected courses se match nahi kar rahe.",
            "Jis course ki registration ki thi woh drop ho gaya.",
            "Enrollment check karein kyun ke registered section blank hai.",
            "Registration office ne selected courses confirm nahi kiye.",
            "Is semester ke enrolled courses portal par nahi hain.",
            "Meri current registration details review karni hain.",
        ],
        "mixed": [
            "Course registration portal par nahi hai after I submitted the form.",
            "Elective add nahi ho raha and the window is still open.",
            "Section change pending hai and classes have started.",
            "Enrollment inactive dikh raha hai even after fee submission.",
            "Registered section blank hai, please review enrollment.",
            "Enrolled courses portal par nahi hain this semester.",
        ],
    },
    {
        "intent": "Request Supporting Documents",
        "category": "Admissions & Registration",
        "english": [
            "I need a bonafide certificate for a passport application.",
            "The transcript request has no document upload option.",
            "Please tell me which documents are required for a migration letter.",
            "My character certificate request is waiting for attachments.",
            "The degree verification form asks for papers I have not been told about.",
            "I need the official enrollment letter for a visa file.",
            "The duplicate ID card request requires supporting papers.",
            "Please confirm the documents needed for a name correction.",
        ],
        "roman": [
            "Passport ke liye bonafide certificate chahiye.",
            "Transcript request mein document upload option nahi hai.",
            "Migration letter ke liye kaun se documents chahiye?",
            "Character certificate request attachments ka wait kar rahi hai.",
            "Degree verification form extra papers maang raha hai.",
            "Visa file ke liye official enrollment letter chahiye.",
        ],
        "mixed": [
            "Bonafide certificate chahiye for the passport application.",
            "Transcript request mein documents upload nahi ho rahe.",
            "Migration letter ke documents clear nahi hain.",
            "Enrollment letter chahiye for the visa file.",
        ],
    },
    {
        "intent": "Request Supporting Documents",
        "category": "Fee & Payment",
        "english": [
            "I need the paid fee receipt for a scholarship file.",
            "The refund request asks for a bank letter I have not been told about.",
            "Please confirm which papers are needed for a fee concession.",
            "The accounts office wants a stamped challan copy.",
            "I cannot upload the payment proof for the hostel deposit.",
            "The scholarship renewal form is missing a document checklist.",
        ],
        "roman": [
            "Scholarship file ke liye paid fee receipt chahiye.",
            "Refund request bank letter maang rahi hai.",
            "Fee concession ke liye kaun se papers chahiye?",
            "Accounts office stamped challan copy maang raha hai.",
            "Hostel deposit ka payment proof upload nahi ho raha.",
            "Scholarship renewal form mein document list nahi hai.",
        ],
        "mixed": [
            "Paid fee receipt chahiye for the scholarship file.",
            "Refund ke liye bank letter maanga gaya hai.",
            "Fee concession papers clear nahi hain.",
            "Hostel deposit proof upload nahi ho raha.",
        ],
    },
    {
        "intent": "Request Additional Information",
        "category": "Technical Support",
        "english": [
            "Please help me.",
            "Something is wrong with the portal.",
            "The system is not working properly.",
            "I have an issue and need assistance.",
            "It is not working.",
            "There is a problem on campus.",
            "Can someone look at this?",
            "I need help with my account.",
        ],
        "roman": [
            "Please meri madad karein.",
            "Portal mein kuch masla hai.",
            "System theek se kaam nahi kar raha.",
            "Mujhe help chahiye.",
            "Yeh kaam nahi kar raha.",
            "Campus par koi problem hai.",
        ],
        "mixed": [
            "Please help me, portal mein issue hai.",
            "System not working hai and I need assistance.",
            "Kuch masla hai with my account.",
            "Help chahiye, it is not working.",
        ],
    },
    {
        "intent": "Request Additional Information",
        "category": "Attendance",
        "english": [
            "There is an attendance problem.",
            "Please check my attendance.",
            "Attendance looks wrong.",
            "I have a query about attendance.",
            "Something is off with the attendance record.",
            "Can you review attendance?",
        ],
        "roman": [
            "Attendance ka masla hai.",
            "Meri attendance check karein.",
            "Attendance theek nahi lag rahi.",
            "Attendance ke bare mein sawal hai.",
            "Attendance record mein kuch ghalat hai.",
            "Attendance review kar dein.",
        ],
        "mixed": [
            "Attendance problem hai, please check.",
            "Meri attendance wrong lag rahi hai.",
            "Attendance record issue hai on the portal.",
            "Please review attendance, kuch ghalat hai.",
        ],
    },
    {
        "intent": "Acknowledge Complaint",
        "category": "Classroom & Laboratory Facilities",
        "english": [
            "The projector was repaired yesterday and is working now.",
            "The classroom fan is running again after maintenance.",
            "The lab power sockets were restored this morning.",
            "The air conditioner is cooling after the service visit.",
            "The broken chair was replaced and the room is usable.",
            "The water leak in the corridor has already been fixed.",
        ],
        "roman": [
            "Projector kal theek ho gaya hai aur ab kaam kar raha hai.",
            "Classroom fan maintenance ke baad chal raha hai.",
            "Lab ke power sockets subah restore ho gaye.",
            "AC service ke baad cooling kar raha hai.",
            "Tooti hui chair replace ho gayi hai.",
            "Corridor ka water leak pehle hi theek ho chuka hai.",
        ],
        "mixed": [
            "Projector repair ho gaya hai and it is working now.",
            "Classroom fan theek hai after maintenance.",
            "Lab sockets restore ho gaye this morning.",
            "AC cooling kar raha hai after the service visit.",
        ],
    },
    {
        "intent": "Acknowledge Complaint",
        "category": "Fee & Payment",
        "english": [
            "The fee portal now shows paid and I am only confirming.",
            "The duplicate payment was reversed and the balance is correct.",
            "The scholarship amount is now visible on the fee page.",
            "The late fee was removed after the accounts review.",
            "The hostel dues receipt is now available.",
            "The refund reached the account and I am acknowledging the update.",
        ],
        "roman": [
            "Fee portal ab paid dikha raha hai, main sirf confirm kar raha hoon.",
            "Duplicate payment reverse ho gayi hai aur balance theek hai.",
            "Scholarship amount ab fee page par nazar aa rahi hai.",
            "Late fee accounts review ke baad hata di gayi.",
            "Hostel dues ki receipt ab available hai.",
            "Refund account mein aa gaya hai.",
        ],
        "mixed": [
            "Fee portal ab paid hai and I am only confirming.",
            "Duplicate payment reverse ho gayi and the balance is correct.",
            "Scholarship amount ab visible hai on the fee page.",
            "Late fee hata di gayi after the accounts review.",
        ],
    },
    {
        "intent": "Urgent Human Review",
        "category": "Classroom & Laboratory Facilities",
        "english": [
            "There is a dangerous exposed electrical wire in the laboratory.",
            "A live wire is hanging near the classroom switchboard.",
            "Students received an electric shock from the lab bench.",
            "Smoke is coming from the projector cabinet.",
            "There is a gas leak smell in the chemistry laboratory.",
            "The ceiling is falling in the tutorial room.",
            "A student is injured near the workshop machines.",
            "The stairwell is unsafe after the railing broke.",
        ],
        "roman": [
            "Laboratory mein dangerous exposed electrical wire hai.",
            "Classroom switchboard ke paas live wire latak rahi hai.",
            "Lab bench se student ko electric shock laga.",
            "Projector cabinet se smoke aa raha hai.",
            "Chemistry lab mein gas leak ki smell hai.",
            "Tutorial room ki ceiling gir rahi hai.",
        ],
        "mixed": [
            "Lab mein dangerous exposed wire hai and students are nearby.",
            "Live wire latak rahi hai near the classroom switchboard.",
            "Electric shock laga from the lab bench.",
            "Chemistry lab mein gas leak smell hai and the room is unsafe.",
        ],
    },
    {
        "intent": "Urgent Human Review",
        "category": "Technical Support",
        "english": [
            "The server room door is open and equipment is sparking.",
            "A burning smell is coming from the network cabinet.",
            "The UPS in the computer lab is smoking.",
            "Sparks came from the lab power strip during practicals.",
            "The campus fire alarm is sounding near the IT office.",
            "A student is trapped in the lift beside the computer lab.",
        ],
        "roman": [
            "Server room ka darwaza khula hai aur equipment sparking kar raha hai.",
            "Network cabinet se jalne ki smell aa rahi hai.",
            "Computer lab ka UPS smoke kar raha hai.",
            "Practical ke dauran lab power strip se sparks nikle.",
            "IT office ke paas fire alarm baj raha hai.",
            "Computer lab ke paas lift mein student phans gaya hai.",
        ],
        "mixed": [
            "Server room mein equipment sparking kar raha hai.",
            "Network cabinet se burning smell aa rahi hai.",
            "Computer lab UPS smoke kar raha hai during class.",
            "Lab power strip se sparks nikle and the practical stopped.",
        ],
    },
    {
        "intent": "Multiple Issues Review",
        "category": "Attendance",
        "english": [
            "My attendance is incorrect and my semester fee is also pending.",
            "The attendance sheet is wrong and the fee portal still shows unpaid.",
            "I was marked absent and my course registration is also missing.",
            "Attendance percentage is low and the hall ticket is blocked.",
            "The biometric device failed and the classroom projector is also down.",
            "My attendance is missing and the exam result is not published.",
        ],
        "roman": [
            "Meri attendance galat hai aur semester fee bhi pending hai.",
            "Attendance sheet ghalat hai aur fee portal unpaid dikha raha hai.",
            "Mujhe absent mark kiya gaya aur course registration bhi missing hai.",
            "Attendance percentage kam hai aur hall ticket block hai.",
            "Biometric fail ho gaya aur classroom projector bhi band hai.",
            "Attendance missing hai aur exam result publish nahi hua.",
        ],
        "mixed": [
            "Attendance incorrect hai and semester fee is also pending.",
            "Attendance sheet wrong hai and fee portal unpaid dikha raha hai.",
            "Absent mark ho gaya and course registration is missing.",
            "Hall ticket blocked hai and attendance percentage is low.",
        ],
    },
    {
        "intent": "Multiple Issues Review",
        "category": "Fee & Payment",
        "english": [
            "The fee is unpaid on the portal and my registration was dropped.",
            "I paid the challan and my attendance is also marked absent incorrectly.",
            "The scholarship is missing and the transcript request is stuck.",
            "Hostel dues are pending and the WiFi account is also locked.",
            "The refund is delayed and the examination fee receipt is missing.",
            "Fee concession was not applied and the course add request failed.",
        ],
        "roman": [
            "Portal par fee unpaid hai aur registration drop ho gayi.",
            "Challan jama kiya aur attendance bhi ghalat absent lagi hai.",
            "Scholarship missing hai aur transcript request atki hui hai.",
            "Hostel dues pending hain aur WiFi account bhi lock hai.",
            "Refund delay hai aur exam fee receipt missing hai.",
            "Fee concession apply nahi hui aur course add request fail ho gayi.",
        ],
        "mixed": [
            "Fee unpaid hai and registration was dropped.",
            "Challan pay kiya but attendance bhi ghalat absent hai.",
            "Scholarship missing hai and transcript request is stuck.",
            "Hostel dues pending hain and WiFi account is locked.",
        ],
    },
    {
        "intent": "Request Device Information",
        "category": "Classroom & Laboratory Facilities",
        "english": [
            "The laboratory oscilloscope will not power on.",
            "The chemistry lab fume hood motor has stopped.",
            "The workshop lathe display is blank.",
            "The physics lab multimeter is giving no reading.",
            "The computer in classroom 12 will not boot.",
            "The document camera on the lectern is dead.",
        ],
        "roman": [
            "Lab ka oscilloscope power on nahi ho raha.",
            "Chemistry lab ka fume hood motor band hai.",
            "Workshop lathe ki display blank hai.",
            "Physics lab multimeter reading nahi de raha.",
            "Classroom 12 ka computer boot nahi ho raha.",
            "Lectern ka document camera kharab hai.",
        ],
        "mixed": [
            "Oscilloscope power on nahi ho raha in the laboratory.",
            "Fume hood motor band hai during the chemistry practical.",
            "Classroom computer boot nahi ho raha before the lecture.",
            "Document camera kharab hai and slides cannot be shown.",
        ],
    },
    {
        "intent": "Request Technical Error Details",
        "category": "Admissions & Registration",
        "english": [
            "The registration portal returns an error when I save courses.",
            "The add-drop page times out before the form is submitted.",
            "My student account cannot open the enrollment screen.",
            "The registration captcha never loads on campus WiFi.",
            "The portal session expires while I select a section.",
            "The course search on the registration page stays blank.",
        ],
        "roman": [
            "Registration portal courses save karte waqt error deta hai.",
            "Add-drop page form submit hone se pehle timeout ho jata hai.",
            "Student account enrollment screen nahi khol raha.",
            "Registration captcha campus WiFi par load nahi hota.",
            "Section select karte waqt portal session expire ho jata hai.",
            "Registration page par course search blank rehti hai.",
        ],
        "mixed": [
            "Registration portal error deta hai when I save courses.",
            "Add-drop page timeout ho jata hai before submit.",
            "Enrollment screen nahi khul rahi on my student account.",
            "Course search blank hai on the registration page.",
        ],
    },
    {
        "intent": "Request Examination Details",
        "category": "Attendance",
        "english": [
            "My attendance shortage blocked the hall ticket and I need the exam details.",
            "The portal says I am ineligible for the final because of attendance.",
            "I need the attendance rule used to stop my exam registration.",
            "The exam slip is withheld and the attendance percentage is unclear.",
            "Please explain the attendance requirement shown on the exam notice.",
            "My admit card is missing after an attendance warning.",
        ],
        "roman": [
            "Attendance shortage ki wajah se hall ticket block hai.",
            "Portal keh raha hai ke attendance ki wajah se final ke liye eligible nahi hoon.",
            "Exam registration rokne wala attendance rule kya hai?",
            "Exam slip withheld hai aur attendance percentage clear nahi.",
            "Exam notice par likhi attendance requirement samjha dein.",
            "Attendance warning ke baad admit card missing hai.",
        ],
        "mixed": [
            "Hall ticket blocked hai because of attendance shortage.",
            "Final ke liye eligible nahi dikha raha due to attendance.",
            "Exam slip withheld hai and attendance percentage is unclear.",
            "Admit card missing hai after the attendance warning.",
        ],
    },
    {
        "intent": "Request Course Information",
        "category": "Admissions & Registration",
        "english": [
            "I need the list of courses I am allowed to register this semester.",
            "Which courses count toward the required credit load?",
            "Please tell me if this elective is open for my program.",
            "The registered program does not show the available course basket.",
            "I want the course codes for the remaining degree requirements.",
            "Can you confirm whether this course is part of my registered scheme?",
        ],
        "roman": [
            "Is semester register karne wale courses ki list chahiye.",
            "Required credit load mein kaun se courses count hote hain?",
            "Kya yeh elective mere program ke liye open hai?",
            "Registered program par available course basket nahi dikh raha.",
            "Degree requirements ke remaining course codes chahiye.",
            "Kya yeh course meri registered scheme ka hissa hai?",
        ],
        "mixed": [
            "Register karne wale courses ki list chahiye this semester.",
            "Credit load mein kaun se courses count hote hain?",
            "Elective mere program ke liye open hai or not?",
            "Course codes chahiye for the remaining degree requirements.",
        ],
    },
    {
        "intent": "Request Payment Reference",
        "category": "Admissions & Registration",
        "english": [
            "Registration is blocked until the admission fee reference is verified.",
            "The portal asks for a paid voucher number before enrollment.",
            "My admission confirmation is waiting for the payment reference.",
            "The seat confirmation page still asks for the challan number.",
            "Enrollment cannot continue because the fee reference is missing.",
            "Please check the admission payment reference I submitted.",
        ],
        "roman": [
            "Admission fee reference verify hone tak registration block hai.",
            "Enrollment se pehle portal paid voucher number maang raha hai.",
            "Admission confirmation payment reference ka wait kar rahi hai.",
            "Seat confirmation page ab bhi challan number maang raha hai.",
            "Fee reference missing hone ki wajah se enrollment ruk gaya.",
            "Jo admission payment reference submit kiya tha woh check karein.",
        ],
        "mixed": [
            "Registration blocked hai until the admission fee reference is verified.",
            "Portal paid voucher number maang raha hai before enrollment.",
            "Admission confirmation payment reference ka wait kar rahi hai.",
            "Fee reference missing hai and enrollment cannot continue.",
        ],
    },
    {
        "intent": "Request Classroom Location",
        "category": "Attendance",
        "english": [
            "Attendance was marked in the wrong classroom.",
            "The biometric device is installed outside a different lab.",
            "I attended class in room 204 but attendance was taken in room 210.",
            "The attendance sheet lists a classroom I was not assigned.",
            "Please confirm the room where today's attendance was recorded.",
            "The class was moved and attendance was marked in the old room.",
        ],
        "roman": [
            "Attendance ghalat classroom mein mark hui.",
            "Biometric device kisi aur lab ke bahar laga hai.",
            "Main room 204 mein tha lekin attendance room 210 mein li gayi.",
            "Attendance sheet par woh classroom hai jo mujhe assign nahi hua.",
            "Aaj attendance kis room mein record hui?",
            "Class shift ho gayi aur attendance purane room mein lagi.",
        ],
        "mixed": [
            "Attendance wrong classroom mein mark hui.",
            "Biometric device different lab ke bahar hai.",
            "Main room 204 mein tha but attendance room 210 mein li gayi.",
            "Class move ho gayi and attendance old room mein lagi.",
        ],
    },
    {
        "intent": "Request Additional Information",
        "category": "Academic & Examination",
        "english": [
            "asdfghjkl xyzabc",
            "qwerty uiop exam",
            "Need help with exams.",
            "There is an academic issue.",
            "Please look into this academic matter.",
            "Something happened with my result.",
        ],
        "roman": [
            "Exam ka masla hai.",
            "Result ke bare mein help chahiye.",
            "Academic issue hai.",
            "Kuch academic masla ho gaya hai.",
            "Is academic baat ko dekh lein.",
            "Result ke sath kuch hua hai.",
        ],
        "mixed": [
            "Exam issue hai, please help.",
            "Result ke bare mein something is wrong.",
            "Academic matter hai and I need help.",
            "Need help with result, details later.",
        ],
    },
]

PREFIXES = {
    "english": ["", "Please note: ", "I am writing because ", "Kindly review this: "],
    "roman": ["", "Baraye meharbani: ", "Main yeh batana chahta hoon ke ", "Please check: "],
    "mixed": ["", "Please check: ", "Kindly note ke ", "I need help: "],
}
SUFFIXES = {
    "english": ["", " Please advise.", " This is affecting my studies.", " Kindly review."],
    "roman": ["", " Meharbani karke dekh lein.", " Is se parhai affect ho rahi hai.", " Please review karein."],
    "mixed": ["", " Please advise.", " Is se studies affect ho rahi hain.", " Kindly review karein."],
}
SPELLING = [
    ("attendance", "attendence"),
    ("portal", "portel"),
    ("semester", "semster"),
    ("projector", "projctor"),
    ("laboratory", "labratory"),
    ("registration", "registation"),
    ("examination", "examinaton"),
    ("receipt", "recipt"),
    ("classroom", "clasroom"),
    ("university", "universty"),
]
NEGATIONS = {
    "english": " This is not a general inquiry.",
    "roman": " Yeh aam sawal nahi hai.",
    "mixed": " This is not a general inquiry, details zaroori hain.",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _apply_spelling(text: str, rng: random.Random) -> str:
    source, target = rng.choice(SPELLING)
    if source in text.lower():
        return re.sub(source, target, text, count=1, flags=re.IGNORECASE)
    return text


class DatasetBuilder:
    def __init__(self):
        self.rows = []
        self.seen = set()
        self.next_id = 1

    def add(self, text, intent, language, group_id, category):
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        key = _normalize(cleaned)
        if not cleaned or key in self.seen:
            return False
        if intent not in INTENTS:
            raise ValueError(intent)
        self.seen.add(key)
        self.rows.append(
            {
                "id": self.next_id,
                "complaint_text": cleaned,
                "response_intent": intent,
                "language": language,
                "group_id": group_id,
                "split": "",
                "category": category,
            }
        )
        self.next_id += 1
        return True


def _expand_family(builder: DatasetBuilder, family: dict, rng: random.Random):
    intent = family["intent"]
    category = family["category"]
    for language, stems in (
        ("english", family["english"]),
        ("roman", family["roman"]),
        ("mixed", family["mixed"]),
    ):
        for index, stem in enumerate(stems):
            group_id = f"{intent}|{category}|{language}|{index}"
            builder.add(stem, intent, language, group_id, category)
            for prefix in PREFIXES[language]:
                for suffix in SUFFIXES[language]:
                    if not prefix and not suffix:
                        continue
                    builder.add(f"{prefix}{stem}{suffix}", intent, language, group_id, category)
            builder.add(
                f"{stem}{NEGATIONS[language]}",
                intent,
                language,
                group_id,
                category,
            )
            spelled = _apply_spelling(stem, rng)
            if spelled != stem:
                builder.add(spelled, intent, language, group_id, category)
            short = stem.split(".")[0]
            if 12 <= len(short) < len(stem):
                builder.add(short, intent, language, group_id, category)


def _assign_splits(rows):
    """Keep each group in one split and balance intents and languages."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for group_id, group_rows in groups.items():
        intent = group_rows[0]["response_intent"]
        language = group_rows[0]["language"]
        strata[(intent, language)].append(group_id)

    split_names = ("train", "validation", "test")
    ratios = {"train": 0.70, "validation": 0.15, "test": 0.15}
    for key in sorted(strata):
        group_ids = list(strata[key])
        rng.shuffle(group_ids)
        counts = {name: 0 for name in split_names}
        total = sum(len(groups[group_id]) for group_id in group_ids)
        targets = {name: ratios[name] * total for name in split_names}
        for group_id in group_ids:
            split = min(
                split_names,
                key=lambda name: (
                    counts[name] / max(targets[name], 1),
                    counts[name],
                ),
            )
            for row in groups[group_id]:
                row["split"] = split
            counts[split] += len(groups[group_id])


def build_dataset():
    rng = random.Random(SEED)
    builder = DatasetBuilder()
    for family in FAMILIES:
        _expand_family(builder, family, rng)
    _assign_splits(builder.rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "complaint_text",
                "response_intent",
                "language",
                "group_id",
                "split",
            ],
        )
        writer.writeheader()
        for row in builder.rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    return builder.rows


def main():
    rows = build_dataset()
    print("rows", len(rows))
    print("unique", len({_normalize(row["complaint_text"]) for row in rows}))
    splits = defaultdict(int)
    languages = defaultdict(int)
    intents = defaultdict(int)
    categories = defaultdict(int)
    groups = defaultdict(set)
    for row in rows:
        splits[row["split"]] += 1
        languages[row["language"]] += 1
        intents[row["response_intent"]] += 1
        categories[row["category"]] += 1
        groups[row["group_id"]].add(row["split"])
    leaked = [group for group, splits_seen in groups.items() if len(splits_seen) > 1]
    print("splits", dict(splits))
    print("languages", dict(languages))
    print("intents", dict(intents))
    print("categories", dict(categories))
    print("groups", len(groups))
    print("leaked_groups", len(leaked))
    if len(rows) < 2000:
        raise SystemExit("Dataset is smaller than 2000 rows.")
    if leaked:
        raise SystemExit("Group leakage detected.")
    missing_categories = [name for name in CATEGORIES if categories[name] == 0]
    if missing_categories:
        raise SystemExit(f"Missing categories: {missing_categories}")
    missing_intents = [name for name in INTENTS if intents[name] == 0]
    if missing_intents:
        raise SystemExit(f"Missing intents: {missing_intents}")


if __name__ == "__main__":
    main()
