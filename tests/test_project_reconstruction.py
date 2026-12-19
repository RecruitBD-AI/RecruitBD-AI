from backend.local_parser import _parse_projects


def test_thesis_metadata_subtitle_research_tools_and_noisy_titles():
    entries = _parse_projects(
        [
            "Undergraduate Thesis: OrbitLab | Lead Technical Researcher",
            "OrbitLab: A Multimodal Framework for Simulated Environments",
            "Authors: Example Author, Another Author",
            "Research Supervisor: Faculty Member",
            "• Evaluated models on 12,340 simulated steps, with a best F1 score of 0.861.",
            "Research Tools: Vision-Language Models, Browser Use, SeeAct, ExampleDataset.",
            "StudyPlace | Scholarship Platform (cid:128)",
            "• Built a scholarship platform with document review.",
            "Technologies: Nuxt 3, Vue.js, TypeScript, PostgreSQL, Prisma ORM, Redis",
            "Risk Radar | Explainable Risk Detection \ufffd",
            "• Evaluated XGBoost and CatBoost for real-time transaction risk assessment.",
            "Technologies: Python, Scikit-learn, XGBoost, CatBoost, SHAP, FastAPI",
            "Drafts | Legal Drafting Platform (cid:128)",
            "• Implemented structured output validation and document generation.",
            "Technologies: TypeScript, Hono, Cloudflare Workers, D1, Nuxt 4, Gemini API, Zod, Vitest",
        ]
    )

    assert len(entries) == 4
    thesis, scholar, fraud, law = entries
    assert thesis.title == "OrbitLab"
    assert "Multimodal Framework" in thesis.description
    assert "12,340" in thesis.description
    assert {"Vision-Language Models", "Browser Use", "SeeAct", "ExampleDataset"} <= set(thesis.tech)
    assert "Example Author" not in thesis.description and "Faculty Member" not in thesis.description
    assert {"Nuxt 3", "Vue.js", "TypeScript", "PostgreSQL", "Prisma ORM", "Redis"} <= set(scholar.tech)
    assert {"Python", "Scikit-learn", "XGBoost", "CatBoost", "SHAP", "FastAPI"} <= set(fraud.tech)
    assert {"TypeScript", "Hono", "Cloudflare Workers", "D1", "Nuxt 4", "Gemini API", "Zod", "Vitest"} <= set(law.tech)
    assert all("customer relationship management" not in entry.tech for entry in entries)
