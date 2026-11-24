"""
Ambiguity and messy-data evaluation cases.

Five categories:
- typo:      misspelt values and columns ("Enginering", "salry")
- synonym:   everyday words for columns, tables and values ("pay", "boss", "ongoing")
- column:    a column that exists in more than one table, question names none ("salary")
- vague:     no threshold or measure given ("high earners", "recent joiners")
- messy:     the data itself is dirty (currency text, lakh / k amounts, mixed date formats,
             inconsistent case, aliases, stray spaces, null markers, duplicate rows)

Questions in the first four categories run on the clean org_v2 data. Messy questions run on
tests/eval/datasets/messy_org and are scored against the same question answered on the clean
copy (messy_org_clean): the answer must be what the data really means.

"gold" lists every acceptable SQL; an answer matching any of them is correct. Ambiguous cases
list each reasonable interpretation (for example, employees only or everyone).
Zero emojis used in this file.
"""

E, M, D, P = "employees_cleaned_v2", "managers_cleaned_v2", "departments_cleaned_v2", "projects_cleaned_v2"

AMBIGUITY_CASES = [
    # ---------------------------------------------------------------- typo
    {"id": "amb-t01", "cat": "typo", "q": "Show employees in the Enginering department",
     "gold": [f"SELECT e.employee_name FROM {E} e JOIN {D} d ON d.department_id = e.department_id WHERE d.department_name = 'Engineering'"]},
    {"id": "amb-t02", "cat": "typo", "q": "Which departments are in Bangaluru?",
     "gold": [f"SELECT department_name FROM {D} WHERE location = 'Bengaluru'"]},
    {"id": "amb-t03", "cat": "typo", "q": "List projects that are activ",
     "gold": [f"SELECT project_name FROM {P} WHERE status = 'Active'"]},
    {"id": "amb-t04", "cat": "typo", "q": "How many employes work in Finanse?",
     "gold": [f"SELECT COUNT(*) FROM {E} e JOIN {D} d ON d.department_id = e.department_id WHERE d.department_name = 'Finance'"]},
    {"id": "amb-t05", "cat": "typo", "q": "Who is the manger of the Markting department?",
     "gold": [f"SELECT m.manager_name FROM {M} m JOIN {D} d ON d.department_id = m.department_id WHERE d.department_name = 'Marketing'"]},
    {"id": "amb-t06", "cat": "typo", "q": "Show the salry of Pooja",
     "gold": [f"SELECT salary FROM {E} WHERE employee_name = 'Pooja'"]},
    {"id": "amb-t07", "cat": "typo", "q": "Which departments are in Bangalore?",
     "gold": [f"SELECT department_name FROM {D} WHERE location = 'Bengaluru'"]},
    # ---------------------------------------------------------------- synonym
    {"id": "amb-s01", "cat": "synonym", "q": "What is the total pay of the HR staff?",
     "gold": [f"SELECT SUM(e.salary) FROM {E} e JOIN {D} d ON d.department_id = e.department_id WHERE d.department_name = 'HR'"]},
    {"id": "amb-s02", "cat": "synonym", "q": "Headcount per department",
     "gold": [f"SELECT d.department_name, COUNT(*) FROM {E} e JOIN {D} d ON d.department_id = e.department_id GROUP BY d.department_name"]},
    {"id": "amb-s03", "cat": "synonym", "q": "Who is the boss of Kavya?",
     "gold": [f"SELECT m.manager_name FROM {E} e JOIN {M} m ON m.manager_id = e.manager_id WHERE e.employee_name = 'Kavya'"]},
    {"id": "amb-s04", "cat": "synonym", "q": "When did Meera join?",
     "gold": [f"SELECT joining_year FROM {E} WHERE employee_name = 'Meera'"]},
    {"id": "amb-s05", "cat": "synonym", "q": "What is the spend on the CRM Automation project?",
     "gold": [f"SELECT budget FROM {P} WHERE project_name = 'CRM Automation'"]},
    {"id": "amb-s06", "cat": "synonym", "q": "Which team does Ishaan belong to?",
     "gold": [f"SELECT d.department_name FROM {E} e JOIN {D} d ON d.department_id = e.department_id WHERE e.employee_name = 'Ishaan'"]},
    {"id": "amb-s07", "cat": "synonym", "q": "List the workers hired in 2022",
     "gold": [f"SELECT employee_name FROM {E} WHERE joining_year = 2022"]},
    {"id": "amb-s08", "cat": "synonym", "q": "What is the compensation of the Finance head?",
     "gold": [f"SELECT m.salary FROM {M} m JOIN {D} d ON d.department_id = m.department_id WHERE d.department_name = 'Finance'"]},
    {"id": "amb-s09", "cat": "synonym", "q": "How many projects are ongoing?",
     "gold": [f"SELECT COUNT(*) FROM {P} WHERE status = 'Active'"]},
    # ---------------------------------------------------------------- column owner
    {"id": "amb-c01", "cat": "column", "q": "What is the average salary?",
     "gold": [f"SELECT AVG(salary) FROM {E}",
              f"SELECT AVG(salary) FROM (SELECT salary FROM {E} UNION ALL SELECT salary FROM {M})"]},
    {"id": "amb-c02", "cat": "column", "q": "Who has the highest salary?",
     "gold": [f"SELECT employee_name FROM {E} ORDER BY salary DESC LIMIT 1",
              f"SELECT manager_name FROM {M} ORDER BY salary DESC LIMIT 1"]},
    {"id": "amb-c03", "cat": "column", "q": "How many people earn more than 100000?",
     "gold": [f"SELECT COUNT(*) FROM (SELECT salary FROM {E} UNION ALL SELECT salary FROM {M}) WHERE salary > 100000"]},
    {"id": "amb-c04", "cat": "column", "q": "Show salaries in Engineering",
     "gold": [f"SELECT e.salary FROM {E} e JOIN {D} d ON d.department_id = e.department_id WHERE d.department_name = 'Engineering'",
              f"SELECT salary FROM (SELECT department_id, salary FROM {E} UNION ALL SELECT department_id, salary FROM {M}) "
              f"WHERE department_id = 'D01'"]},
    {"id": "amb-c05", "cat": "column", "q": "Which department has the largest budget?",
     "gold": [f"SELECT d.department_name FROM {P} p JOIN {D} d ON d.department_id = p.department_id GROUP BY d.department_name ORDER BY SUM(p.budget) DESC LIMIT 1"]},
    # ---------------------------------------------------------------- vague
    {"id": "amb-v01", "cat": "vague", "q": "Who are the high earners?",
     "gold": [f"SELECT employee_name FROM {E} WHERE salary > (SELECT AVG(salary) FROM {E})",
              f"SELECT employee_name FROM {E} ORDER BY salary DESC LIMIT 3"]},
    {"id": "amb-v02", "cat": "vague", "q": "List the recent joiners",
     "gold": [f"SELECT employee_name FROM {E} WHERE joining_year = (SELECT MAX(joining_year) FROM {E})",
              f"SELECT employee_name FROM {E} WHERE joining_year >= (SELECT MAX(joining_year) - 1 FROM {E})"]},
    {"id": "amb-v03", "cat": "vague", "q": "Which are the big projects?",
     "gold": [f"SELECT project_name FROM {P} WHERE budget > (SELECT AVG(budget) FROM {P})"]},
    {"id": "amb-v04", "cat": "vague", "q": "Which departments are small?",
     "gold": [f"SELECT d.department_name FROM {D} d JOIN {E} e ON e.department_id = d.department_id GROUP BY d.department_name "
              f"HAVING COUNT(*) < (SELECT COUNT(*) * 1.0 / COUNT(DISTINCT department_id) FROM {E})"]},
    {"id": "amb-v05", "cat": "vague", "q": "Show the low earners",
     "gold": [f"SELECT employee_name FROM {E} WHERE salary < (SELECT AVG(salary) FROM {E})",
              f"SELECT employee_name FROM {E} ORDER BY salary ASC LIMIT 3"]},
    {"id": "amb-v06", "cat": "vague", "q": "Which is the top department?",
     "gold": [f"SELECT d.department_name FROM {E} e JOIN {D} d ON d.department_id = e.department_id GROUP BY d.department_name ORDER BY COUNT(*) DESC LIMIT 1"]},
    {"id": "amb-v07", "cat": "vague", "q": "Who are the longest-serving employees?",
     "gold": [f"SELECT employee_name FROM {E} WHERE joining_year = (SELECT MIN(joining_year) FROM {E})"]},
]

# Messy-data questions: asked on messy_org, scored against the clean copy (table names: departments,
# employees, managers, projects; projects has a start_date column)
MESSY_CASES = [
    {"id": "messy-01", "cat": "messy", "q": "How many employees are there?",
     "gold": ["SELECT COUNT(*) FROM employees"]},
    {"id": "messy-02", "cat": "messy", "q": "What is the total salary of Engineering employees?",
     "gold": ["SELECT SUM(e.salary) FROM employees e JOIN departments d ON d.department_id = e.department_id WHERE d.department_name = 'Engineering'"]},
    {"id": "messy-03", "cat": "messy", "q": "List the active projects",
     "gold": ["SELECT project_name FROM projects WHERE status = 'Active'"]},
    {"id": "messy-04", "cat": "messy", "q": "Which departments are located in Bengaluru?",
     "gold": ["SELECT department_name FROM departments WHERE location = 'Bengaluru'"]},
    {"id": "messy-05", "cat": "messy", "q": "What is the total budget of completed projects?",
     "gold": ["SELECT SUM(budget) FROM projects WHERE status = 'Completed'"]},
    {"id": "messy-06", "cat": "messy", "q": "Which projects started in 2024?",
     "gold": ["SELECT project_name FROM projects WHERE start_date LIKE '2024%'"]},
    {"id": "messy-07", "cat": "messy", "q": "What is the average salary in Sales?",
     "gold": ["SELECT AVG(e.salary) FROM employees e JOIN departments d ON d.department_id = e.department_id WHERE d.department_name = 'Sales'"]},
    {"id": "messy-08", "cat": "messy", "q": "Which employees joined before 2022?",
     "gold": ["SELECT employee_name FROM employees WHERE joining_year < 2022"]},
    {"id": "messy-09", "cat": "messy", "q": "Which project started first?",
     "gold": ["SELECT project_name FROM projects ORDER BY start_date ASC LIMIT 1"]},
    {"id": "messy-10", "cat": "messy", "q": "What is Arjun's designation?",
     "gold": ["SELECT designation FROM employees WHERE employee_name = 'Arjun'"]},
    {"id": "messy-11", "cat": "messy", "q": "How many projects have a budget above 100000?",
     "gold": ["SELECT COUNT(*) FROM projects WHERE budget > 100000"]},
    {"id": "messy-12", "cat": "messy", "q": "What is the total budget for each status?",
     "gold": ["SELECT status, SUM(budget) FROM projects GROUP BY status"]},
    {"id": "messy-13", "cat": "messy", "q": "Which manager has the highest salary?",
     "gold": ["SELECT manager_name FROM managers ORDER BY salary DESC LIMIT 1"]},
    {"id": "messy-14", "cat": "messy", "q": "How many employees have a phone number on record?",
     "gold": ["SELECT COUNT(*) FROM (SELECT DISTINCT employee_id FROM employees) WHERE employee_id IN ('E001','E005','E007','E009','E011')"]},
]
