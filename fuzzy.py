# Fuzzy diabetes-risk system (Mamdani rules + weighted average defuzzification),
# written the same way as the fuzzy logic lectures (Lec 10 & 11).
#
# Input : one patient's RAW Glucose (mg/dL, 2-hour test), BMI and Age (years)
# Output: memberships of every input set + a crisp risk score between 0 and 1
#
# The set limits come from medical guidelines, not from the data:
#   Glucose (2-hour oral glucose tolerance test, WHO/ADA):
#       below 140 normal, 140-199 impaired (pre-diabetes), 200 and above diabetic
#   BMI (WHO): below 25 normal, 25-30 overweight, 30 and above obese
#   Age (ADA screening): risk grows from about 35 and clearly after 45


# ---------- membership in a triangle {a, b, c} ----------
def tri(x, a, b, c):
    if x == b:
        return 1.0
    if a < x < b:                 # rising side
        return (x - a) / (b - a)
    if b < x < c:                 # falling side
        return (c - x) / (c - b)
    return 0.0                    # outside


# ---------- membership in a trapezoid {a, b, c, d} ----------
def trap(x, a, b, c, d):
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    if c < x < d:
        return (d - x) / (d - c)
    return 0.0


# ---------- operations ----------
def AND(a, b):
    return min(a, b)


def OR(a, b):
    return max(a, b)


def NOT(a):
    return 1 - a


# ---------- input sets (trapezoids: a, b, c, d) ----------
# neighbouring sets overlap so that each one is 0.5 exactly at the medical limit
# (glucose 140 and 200, BMI 25 and 30, age 35 and 50)
GLUCOSE = {"normal": (0, 0, 130, 150), "impaired": (130, 150, 190, 210), "diabetic": (190, 210, 1000, 1000)}
BMI = {"normal": (0, 0, 23, 27), "overweight": (23, 27, 28, 32), "obese": (28, 32, 100, 100)}
AGE = {"young": (0, 0, 30, 40), "middle": (30, 40, 45, 55), "old": (45, 55, 150, 150)}

# ---------- output sets (risk between 0 and 1, triangles) ----------
RISK = {"low": (0, 0.2, 0.4), "medium": (0.3, 0.5, 0.7), "high": (0.6, 0.8, 1.0)}


def centroid(points):
    return sum(points) / len(points)     # (a+b+c)/3


def weighted_average(strengths, centroids):
    top = sum(s * c for s, c in zip(strengths, centroids))
    bottom = sum(strengths)
    if bottom == 0:                      # no rule fired (cannot happen with these sets)
        return 0.5
    return top / bottom


def fuzzify(x, sets):
    return {name: trap(x, *points) for name, points in sets.items()}


# Step 1: fuzzification of one patient
def memberships(glucose, bmi, age):
    return fuzzify(glucose, GLUCOSE), fuzzify(bmi, BMI), fuzzify(age, AGE)


# Step 2: rule evaluation. Rules with the same output set are joined with OR (max).
def evaluate_rules(g, b, a):
    high = OR(g["diabetic"],                              # R1 diabetic glucose -> high
              OR(AND(g["impaired"], b["obese"]),          # R2 impaired and obese -> high
                 AND(g["impaired"], a["old"])))           # R3 impaired and old -> high
    medium = OR(AND(g["impaired"], b["overweight"]),      # R4 impaired and overweight -> medium
                OR(AND(g["impaired"], b["normal"]),       # R5 impaired and normal weight -> medium
                   AND(g["normal"], AND(b["obese"], a["old"]))))  # R6 normal, obese and old -> medium
    low = OR(AND(g["normal"], AND(b["obese"], NOT(a["old"]))),    # R7 normal, obese, not old -> low
             OR(AND(g["normal"], b["overweight"]),        # R8 normal and overweight -> low
                AND(g["normal"], b["normal"])))           # R9 normal and normal weight -> low
    return {"low": low, "medium": medium, "high": high}


# Steps 3 + 4: aggregation + defuzzification -> crisp risk score
def risk_score(glucose, bmi, age):
    g, b, a = memberships(glucose, bmi, age)
    rules = evaluate_rules(g, b, a)
    names = list(rules)
    return weighted_average([rules[n] for n in names], [centroid(RISK[n]) for n in names])


if __name__ == "__main__":
    for glucose, bmi, age in [(95, 22, 25), (150, 34, 50), (210, 28, 30), (130, 31, 60)]:
        g, b, a = memberships(glucose, bmi, age)
        rules = evaluate_rules(g, b, a)
        print(f"glucose={glucose} bmi={bmi} age={age}")
        print("  rules:", {k: round(v, 2) for k, v in rules.items()},
              " risk =", round(risk_score(glucose, bmi, age), 3))
