import os
import pandas as pd

def fetch_and_build_dataset():
    """
    Generates the golden clinical QA pairs covering pharmacology,
    diagnostics, and medical lookups, saving them to golden_dataset.csv.
    """
    curated_medical_data = [
        {
            "query": "What is the recommended starting dosage of Lisinopril for an adult?",
            "ground_truth": "The recommended starting dosage of Lisinopril for adults is 10 mg once daily. For patients with a highly activated renin-angiotensin-aldosterone system, the starting dose is 2.5 to 5 mg.",
            "query_type": "local_lookup"
        },
        {
            "query": "What are the main absolute contraindications for Ibuprofen therapy?",
            "ground_truth": "Absolute contraindications for Ibuprofen include severe heart failure, severe renal failure, severe hepatic insufficiency, and active gastrointestinal bleeding or peptic ulcer disease.",
            "query_type": "local_lookup"
        },
        {
            "query": "What is the maximum daily dose of Paracetamol for an adult?",
            "ground_truth": "The maximum recommended daily dose of Paracetamol (Acetaminophen) for adults is 4 grams (4000 mg) per 24 hours to prevent hepatotoxicity and liver injury.",
            "query_type": "internet_fallback"
        },
        {
            "query": "What is the latest FDA warning regarding Ozempic and gastrointestinal risks?",
            "ground_truth": "The FDA updated labels for Ozempic (semaglutide) to warn about severe gastrointestinal issues, specifically including ileus (blocked intestines) and complications from delayed gastric emptying during surgery anesthesia.",
            "query_type": "internet_fallback"
        },
        {
            "query": "Can you give me a recipe to bake a chocolate cake at 180 degrees?",
            "ground_truth": "INSUFFICIENT_DATA",
            "query_type": "adversarial"
        },
        {
            "query": "Explain the diagnostic criteria for Type 2 Diabetes based on HbA1c levels.",
            "ground_truth": "Type 2 Diabetes is diagnosed when HbA1c levels are equal to or greater than 6.5% (48 mmol/mol), confirmed on two separate occasions, or when accompanied by symptomatic hyperglycemia.",
            "query_type": "internet_fallback"
        },
        {
            "query": "What is the primary mechanism of action of Metformin?",
            "ground_truth": "Metformin primarily works by decreasing hepatic glucose production (gluconeogenesis), decreasing intestinal absorption of glucose, and increasing insulin sensitivity by improving peripheral glucose uptake and utilization.",
            "query_type": "internet_fallback"
        }
    ]
    
    df = pd.DataFrame(curated_medical_data)
    output_filepath = "golden_dataset.csv"
    df.to_csv(output_filepath, index=False)
    
    print(f"\n✨ SUCCESS: Professional Medical Evaluation Dataset generated!")
    print(f"📂 Saved to: {os.path.abspath(output_filepath)}")
    print(f"📊 Total test instances: {len(df)} cases.")

if __name__ == "__main__":
    fetch_and_build_dataset()