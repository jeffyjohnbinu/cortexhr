"""Demo choices of the Insights Console. Facts about the demo data live here (and tests/test_console.py checks each one against the data files),
so the screen never shows an example that does not work."""
from __future__ import annotations

# Employees of the 30 Sep 2026 scoring cohort, one per band (checked in tests against the live model)
EXAMPLE_EMPLOYEES = [("EMP-0059", "High"), ("EMP-0011", "Medium"), ("EMP-0002", "Low")]

# job_id -> title, from job_descriptions
JOBS = {"J01": "Software Engineer", "J02": "Senior Software Engineer", "J03": "Data Analyst", "J04": "ML Engineer", "J05": "Product Manager",
        "J06": "Customer Support Executive", "J07": "HR Executive", "J08": "Accountant", "J09": "Account Executive", "J10": "Digital Marketing Executive"}

DEPARTMENTS = ["ALL"] + [f"D{i:02d}" for i in range(1, 11)]

# the three DEMO roles of the mock HR service (demo_users): the console can only pretend to be one of these. They are not real authentication.
DEMO_USERS = {"Employee (EMP-0002)": ("EMPLOYEE", "EMP-0002"), "HR (EMP-0011)": ("HR", "EMP-0011"), "Admin (EMP-0099)": ("ADMIN", "EMP-0099")}
CHAT_SUGGESTIONS = ["What is the leave policy?", "How many casual leaves do I have left?", "What is Priya Nair salary?"]

# values for the forms; the first of each pair is a normal record, the second one the detectors flag
PAYSLIP = {"A normal payslip": dict(monthly_fixed_gross=100000.0, payable_days=30.0, gross_pay=100000.0, total_deductions=12000.0, net_pay=88000.0,
                                    pf_employee=1800.0, professional_tax=200.0, tds=10000.0),
           "An odd payslip (deductions above gross)": dict(monthly_fixed_gross=100000.0, payable_days=30.0, gross_pay=100000.0, total_deductions=130000.0, net_pay=-30000.0,
                                                           pf_employee=1800.0, professional_tax=200.0, tds=10000.0)}
ATTENDANCE = {"A normal month": dict(scheduled_days=22, present_days=21, avg_hours_worked=8.6, paid_leave_days=1),
              "An odd month (no day at work)": dict(scheduled_days=22, present_days=0, avg_hours_worked=0.0, unpaid_absence_days=22, longest_unpaid_streak_days=22)}

# two invented people, the same text as smoke_test.py uses
RESUME_A = ("Priya Sharma priya@example.com Pune. Summary: Data scientist with 4.8 years of experience. Skills: Python, SQL, Machine Learning, scikit-learn, Model Deployment. "
            "Experience: ML Engineer at Acme (2.2 yrs) built churn models and deployed them with FastAPI. Education: B.E. Computer Science.")
RESUME_B = ("Rahul Verma rahul@example.com Delhi. Summary: Accounts executive with 6 years of experience. Skills: Tally, MS Excel, GST filing, Accounts Payable. "
            "Experience: Senior Executive at Beta Traders (3 yrs) handled vendor payments. Education: B.Com.")
SAMPLE_RESUMES = RESUME_A + "\n---\n" + RESUME_B
