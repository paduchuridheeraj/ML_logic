from flask import Flask, render_template, request
from ml_module.predict import predict_career_using_clustering

app = Flask(__name__)

# Skills required mapping (you can expand later or load from DB)
SKILLS_REQUIRED = {
    "Data Scientist": [
        "Python", "Statistics", "Machine Learning", "Data Visualization", "SQL", "Pandas", "Numpy"
    ],
    "Software Engineer": [
        "Data Structures & Algorithms", "System Design", "C++/Java/Python", "Unit Testing", "Version Control (Git)"
    ],
    "Backend Developer": [
        "APIs/REST", "Databases (SQL/NoSQL)", "Docker", "Caching", "Concurrency", "Python/Java/Node.js"
    ],
    "Frontend Developer": [
        "HTML/CSS/JS", "React/Angular/Vue", "Responsive Design", "Browser Debugging", "Accessibility"
    ],
    "Product Manager": [
        "Product Thinking", "Communication", "User Research", "Analytics (SQL)", "Roadmapping", "Stakeholder Mgmt"
    ],
    "UI/UX Designer": [
        "Figma/Sketch", "User Research", "Prototyping", "Visual Design", "Usability Testing"
    ],
    "DevOps Engineer": [
        "Linux", "Docker", "Kubernetes", "CI/CD", "Cloud (AWS/Azure/GCP)", "Monitoring"
    ],
    "Business Analyst": [
        "SQL", "Excel/BI tools", "Requirement Analysis", "Stakeholder Communication", "Domain Knowledge"
    ]
}

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            # Read base fields
            cgpa = float(request.form.get("cgpa", 0))

            # Read many skill inputs (fallback to 0)
            cpp = float(request.form.get("cpp", 0))
            python_skill = float(request.form.get("python_skill", 0))
            dsa = float(request.form.get("dsa", 0))
            ml_skill = float(request.form.get("ml_skill", 0))
            sql_skill = float(request.form.get("sql_skill", 0))
            html_skill = float(request.form.get("html_skill", 0))
            design_skill = float(request.form.get("design_skill", 0))
            cloud_skill = float(request.form.get("cloud_skill", 0))
            system_design = float(request.form.get("system_design", 0))
            communication = float(request.form.get("communication", 0))

            # Interests
            interest_research = float(request.form.get("interest_research", 0))
            interest_coding = float(request.form.get("interest_coding", 0))
            interest_design = float(request.form.get("interest_design", 0))
            interest_management = float(request.form.get("interest_management", 0))

            mbti_type = request.form.get("mbti_type", "").strip()

            # Derive the 'technical_skill' as a weighted average of core skills
            # Weights: DSA(1.2), cpp(1.0), python(1.0), sql(0.8), cloud(0.8), html(0.7)
            weights = {
                "dsa": 1.2, "cpp": 1.0, "python": 1.0,
                "sql": 0.8, "cloud": 0.8, "html": 0.7
            }
            weighted_sum = (dsa*weights["dsa"] + cpp*weights["cpp"] + python_skill*weights["python"]
                            + sql_skill*weights["sql"] + cloud_skill*weights["cloud"] + html_skill*weights["html"])
            weight_total = sum(weights.values())
            technical_skill = weighted_sum / weight_total

            # research_interest use interest_research and ml_skill influence
            research_interest = (interest_research * 0.7 + ml_skill * 0.3)

            # Map MBTI type -> numeric scores if known (simple mapping; can be improved)
            mbti_map = {
               # simple example (INTJ => I(-1), N(+1), T(+1), J(+1))
               "INTJ": {"ei": -8, "sn": 6, "tf": 6, "jp": 6},
               "INTP": {"ei": -7, "sn": 5, "tf": 5, "jp": -4},
               "ENFP": {"ei": 7, "sn": -5, "tf": -4, "jp": -5},
               # add more types as needed...
            }
            mbti_scores = mbti_map.get(mbti_type.upper(), {"ei": 0, "sn": 0, "tf": 0, "jp": 0})

            user_data = {
                "cgpa": cgpa,
                "mbti_E_I": mbti_scores["ei"],
                "mbti_S_N": mbti_scores["sn"],
                "mbti_T_F": mbti_scores["tf"],
                "mbti_J_P": mbti_scores["jp"],
                "technical_skill": technical_skill,
                "research_interest": research_interest
            }

            career_scores, cluster_id = predict_career_using_clustering(user_data)

            # sort results for display
            sorted_results = sorted(career_scores.items(), key=lambda x: x[1], reverse=True)

            return render_template(
                "results.html",
                cgpa=cgpa,
                mbti_type=mbti_type,
                technical_skill=round(technical_skill, 2),
                research_interest=round(research_interest, 2),
                cluster_id=cluster_id,
                results=sorted_results,
                skills_required=SKILLS_REQUIRED
            )

        except Exception as e:
            return f"Error: {e}", 500

    return render_template("form.html")

if __name__ == "__main__":
    app.run(debug=True)
