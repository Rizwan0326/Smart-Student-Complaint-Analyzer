# REST API Documentation

The **Smart Student Complaint Analyzer** exposes REST-style API endpoints for integrations, mobile clients, and external grievance portals.

---

## 1. NLP Real-Time Inference

### `POST /api/analyze`
Executes real-time natural language processing without modifying the database.

#### Request Headers:
`Content-Type: application/json`

#### Request Body:
```json
{
  "text": "The Wi-Fi in the central library is down and not working for 2 days."
}
```

#### Response: `200 OK`
The JSON object contains `category`, `confidence`, `sentiment`, `sentiment_score`, `priority`, `department`, and `keywords`. `category` is one of the six saved classes. `department` is the current office stored for that category. `confidence` is the largest Naive Bayes class probability as a percentage, or null when the model does not provide one. Invalid JSON, a non-string `text` value, or fewer than five characters returns HTTP 400.

---

## 2. Complaint Management Endpoints

### `GET /api/complaints`
Retrieve a list of complaints.
- An approved **student** receives only that student's complaints.
- **Department staff** receive only their assigned department.
- An **administrator** receives every complaint.
- A pending or rejected student receives HTTP 403.

#### Response: `200 OK`
```json
{
  "count": 1,
  "complaints": [
    {
      "id": 1,
      "student_id": 2,
      "student_name": "Ali Raza",
      "student_email": "242715@students.au.edu.pk",
      "title": "Wi-Fi in Central Library is constantly disconnecting",
      "description": "The campus Wi-Fi router on the second floor has not been functioning...",
      "category": "Technical Support",
      "sentiment": "Negative",
      "sentiment_score": -0.48,
      "priority": "High",
      "department": "IT Department",
      "confidence": 94.2,
      "keywords": ["Wifi", "Library", "Router", "Disconnect"],
      "status": "Resolved",
      "admin_response": "IT Support replaced the access point.",
      "created_at": "2026-09-10 14:30:00",
      "updated_at": "2026-09-11 09:15:00"
    }
  ]
}
```

---

### `POST /api/complaints`
Submit a new student grievance. The system will automatically execute NLP analysis on the text and persist the record.

#### Request Body:
```json
{
  "title": "Water cooler in block B is broken",
  "description": "There is no drinking water on the second floor for the past 24 hours."
}
```

#### Response: `201 Created`
```json
{
  "message": "Complaint submitted successfully",
  "complaint": {
    "id": 23,
    "title": "Water cooler in block B is broken",
    "category": "Infrastructure",
    "priority": "High",
    "status": "Pending",
    "confidence": 91.8
  }
}
```

---

### `PUT /api/complaints/<id>`
Update complaint status, assigned department, or post an official admin response (Admin only).

#### Request Body:
```json
{
  "status": "In Progress",
  "department": "Facilities & Maintenance",
  "admin_response": "Maintenance technician dispatched to replace water filter valve."
}
```

#### Response: `200 OK`
```json
{
  "message": "Complaint updated successfully",
  "complaint": { ... }
}
```

---

### `DELETE /api/complaints/<id>`
Delete a complaint record (Admin only).

#### Response: `200 OK`
```json
{
  "message": "Complaint #23 deleted successfully"
}
```
